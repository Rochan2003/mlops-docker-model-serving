"""Measures the course setup against this one: image size, rebuild time and startup time.

Usage: python scripts/measure.py --runs 3
"""

import argparse
import json
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "baseline"
OUT = ROOT / "evidence" / "measurements.json"
OS_NAMES = {"Darwin": "macOS"}


def sh(*cmd, cwd=ROOT, check=True):
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=True)


def timed_build(context, tag, target=None):
    """Builds an image and returns how long it took in seconds."""
    cmd = ["docker", "build", "-q", "-t", tag] + (["--target", target] if target else [])
    start = time.perf_counter()
    sh(*cmd, str(context))
    return round(time.perf_counter() - start, 2)


def image_size(image):
    """Size on disk, measured as root so no folder is skipped, and the gzipped layers."""
    disk_kb = int(sh("docker", "run", "--rm", "--user", "root", "--entrypoint", "sh", image,
                     "-c", "du -sxk / | cut -f1").stdout)
    gz_bytes = int(subprocess.run(f"docker save {image} | gzip -c | wc -c", shell=True,
                                  check=True, text=True, capture_output=True).stdout)
    return {"disk_mb": round(disk_kb / 1024, 1), "download_mb": round(gz_bytes / 1024 ** 2, 1)}


def copy_of(src, files):
    """A throwaway copy of a build context, so measuring never edits the repo."""
    tmp = Path(tempfile.mkdtemp(prefix="measure-"))
    for name in files:
        if (src / name).is_dir():
            shutil.copytree(src / name, tmp / name)
        else:
            shutil.copy2(src / name, tmp / name)
    return tmp


def course_copy():
    return copy_of(BASELINE, ["dockerfile", "docker-compose.yml", "requirements.txt", "src"])


def own_copy():
    return copy_of(ROOT, ["Dockerfile", ".dockerignore", "train", "serve"])


def summary(runs):
    return {"runs": runs, "median": round(statistics.median(runs), 2)}


def rebuilds(context, tag, edited_file, runs, target=None):
    """Rebuild time after appending one comment line to a source file, repeated."""
    timed_build(context, tag, target)                      # warm the cache first
    times = []
    for i in range(runs):
        with open(context / edited_file, "a") as fh:
            fh.write(f"\n# change {i} {time.time()}\n")
        times.append(timed_build(context, tag, target))
        print(f"  rebuild {i + 1}: {times[-1]}s", flush=True)
    return summary(times)


def wait_until(answered, timeout=1800):
    deadline = time.time() + timeout
    while not answered():
        if time.time() > deadline:
            raise TimeoutError("server never answered")
        time.sleep(0.1)


def course_answers():
    probe = "import urllib.request; urllib.request.urlopen('http://localhost:4000/', timeout=2)"
    return subprocess.run(["docker", "exec", "ml_serving", "python", "-c", probe],
                          capture_output=True).returncode == 0


def own_answers():
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        return True
    except OSError:
        return False


def startups(compose_dir, project, services, answered, runs):
    """Time from docker compose up until the server answers, starting from nothing each run."""
    compose = ["docker", "compose", "-p", project]
    times = []
    for i in range(runs):
        sh(*compose, "down", "-v", cwd=compose_dir)
        start = time.perf_counter()
        sh(*compose, "up", "-d", *services, cwd=compose_dir)
        wait_until(answered)
        times.append(round(time.perf_counter() - start, 2))
        print(f"  up {i + 1}: {times[-1]}s", flush=True)
    sh(*compose, "down", "-v", cwd=compose_dir)
    return summary(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    print("building this repo's images", flush=True)
    sh("docker", "compose", "build")
    sh("docker", "pull", "-q", "python:3.10-slim")        # so no run includes a base image pull

    print("building the course image and a slim base version of it", flush=True)
    course = course_copy()
    timed_build(course, "course-lab:measure")
    slim = course_copy()
    dockerfile = slim / "dockerfile"
    dockerfile.write_text(re.sub(r"FROM python:3\.10 ", "FROM python:3.10-slim ", dockerfile.read_text()))
    timed_build(slim, "course-lab-slim:measure")

    sizes = {}
    for key, image in [("course", "course-lab:measure"), ("course_slim_base", "course-lab-slim:measure"),
                       ("serve", "iris-serve:latest"), ("train", "iris-train:latest")]:
        sizes[key] = {"image": image, **image_size(image)}
        print(f"size {key}: {sizes[key]}", flush=True)

    print("rebuild after a code change", flush=True)
    deps_first = course_copy()
    dockerfile = deps_first / "dockerfile"
    # Only the serving stage installs with --trusted-host, so only that stage is reordered.
    text = dockerfile.read_text().replace("COPY src/main.py /app/\n", "")
    text = text.replace("pypi.python.org -r requirements.txt\n",
                        "pypi.python.org -r requirements.txt\nCOPY src/main.py /app/\n")
    dockerfile.write_text(text)
    rebuild = {
        "course": rebuilds(course_copy(), "course-lab:measure", "src/main.py", args.runs),
        "course_deps_first": rebuilds(deps_first, "course-lab-deps-first:measure", "src/main.py", args.runs),
        "serve": rebuilds(own_copy(), "iris-serve:measure", "serve/app.py", args.runs, target="serve"),
    }

    print("docker compose up to the first answer", flush=True)
    startup = {
        "course": startups(course_copy(), "course-measure", [], course_answers, args.runs),
        "serve": startups(ROOT, "iris", ["server"], own_answers, args.runs),
    }

    info = json.loads(sh("docker", "info", "--format", "json").stdout)
    OUT.write_text(json.dumps({
        "measured": date.today().isoformat(),
        "machine": {"host": f"{OS_NAMES.get(platform.system(), platform.system())} {platform.machine()}",
                    "docker": info["ServerVersion"], "cpus": info["NCPU"],
                    "docker_memory_gb": round(info["MemTotal"] / 1024 ** 3, 1)},
        "runs": args.runs,
        "image_size": sizes,
        "rebuild_after_code_change_s": rebuild,
        "up_to_first_answer_s": startup,
    }, indent=2) + "\n")
    print(f"[measure] wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
