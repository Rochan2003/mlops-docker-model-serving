"""Checks on the built images, and on a container started from them.

Needs Docker and the images from: docker compose build
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.docker

ROOT = Path(__file__).resolve().parents[1]
SERVE, TRAIN = "iris-serve:latest", "iris-train:latest"


def docker(*args, check=False):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=300,
                          check=check, cwd=ROOT)


def disk_mb(image):
    """Unpacked size, measured inside the container as root so nothing is skipped."""
    out = docker("run", "--rm", "--user", "root", "--entrypoint", "sh", image,
                 "-c", "du -sxk / | cut -f1", check=True)
    return int(out.stdout) / 1024


def test_serving_image_has_no_tensorflow():
    result = docker("run", "--rm", SERVE, "python", "-c", "import tensorflow")

    assert result.returncode != 0
    assert "No module named 'tensorflow'" in result.stderr


def test_training_image_does_have_tensorflow():
    assert docker("run", "--rm", TRAIN, "python", "-c", "import tensorflow").returncode == 0


def test_serving_image_is_a_fraction_of_the_training_image():
    serve = disk_mb(SERVE)

    assert serve < 350
    assert serve < disk_mb(TRAIN) / 3


@pytest.mark.parametrize("image", [SERVE, TRAIN])
def test_images_run_as_a_normal_user(image):
    assert docker("run", "--rm", image, "id", "-u", check=True).stdout.strip() == "1000"


def test_serving_image_has_a_healthcheck():
    out = docker("image", "inspect", SERVE, "--format", "{{json .Config.Healthcheck}}", check=True)

    assert "/health" in out.stdout


def test_trainer_refuses_a_weak_model():
    result = docker("run", "--rm", "-e", "MIN_ACCURACY=1.01", TRAIN)

    assert result.returncode == 1
    assert "nothing written" in result.stdout


def test_training_twice_gives_the_same_model_file():
    """Fixed seeds and deterministic ops, so a rerun on the same machine is identical byte for byte."""
    script = "python train.py --out /tmp/model > /dev/null && sha256sum /tmp/model/model.tflite"
    first = docker("run", "--rm", TRAIN, "sh", "-c", script, check=True).stdout.split()[0]
    second = docker("run", "--rm", TRAIN, "sh", "-c", script, check=True).stdout.split()[0]

    assert first == second


def test_server_runs_locked_down_in_compose():
    config = json.loads(docker("compose", "config", "--format", "json", check=True).stdout)
    server = config["services"]["server"]

    assert server["read_only"] is True
    assert server["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in server["security_opt"]


@pytest.fixture(scope="module")
def committed_model_server():
    """The serving image running the model committed in artifacts/, on a spare port."""
    name = "iris-test-server"
    docker("rm", "-f", name)
    docker("run", "-d", "--name", name, "-p", "18080:8080",
           "-v", f"{ROOT / 'artifacts'}:/models:ro", SERVE, check=True)
    base = "http://localhost:18080"
    deadline = time.time() + 60
    while True:
        try:
            urllib.request.urlopen(f"{base}/health", timeout=2)
            break
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.5)
    yield base
    docker("rm", "-f", name)


def test_same_predictions_as_the_machine_that_recorded_them(committed_model_server):
    """The reference was recorded on an arm64 Mac. In CI this runs on an x86 runner."""
    ref = json.loads((ROOT / "artifacts" / "reference-predictions.json").read_text())
    request = urllib.request.Request(f"{committed_model_server}/predict",
                                     data=json.dumps({"instances": ref["instances"]}).encode(),
                                     headers={"Content-Type": "application/json"})
    got = json.load(urllib.request.urlopen(request, timeout=10))["predictions"]

    assert len(got) == len(ref["predictions"])
    for mine, recorded in zip(got, ref["predictions"]):
        assert mine["class"] == recorded["class"]
        for name, p in recorded["probabilities"].items():
            assert mine["probabilities"][name] == pytest.approx(p, abs=1e-5)
