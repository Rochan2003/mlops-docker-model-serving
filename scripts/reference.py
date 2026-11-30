"""Records the server's predictions for a fixed set of flowers, to compare other machines against.

Usage: python scripts/reference.py http://localhost:8000
"""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "reference-predictions.json"

# Real iris flowers near the versicolor and virginica boundary, where a small numeric
# difference between machines would change the answer first.
BORDERLINE = [[5.9, 3.2, 4.8, 1.8], [6.0, 2.7, 5.1, 1.6], [6.3, 2.8, 5.1, 1.5], [4.9, 2.5, 4.5, 1.7]]


def main(base):
    info = json.loads((ROOT / "artifacts" / "model.json").read_text())
    instances = info["test_set"]["x"] + BORDERLINE

    request = urllib.request.Request(f"{base}/predict", data=json.dumps({"instances": instances}).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        predictions = json.load(response)["predictions"]

    platform = subprocess.run(["docker", "image", "inspect", "iris-serve:latest", "--format",
                               "{{.Os}}/{{.Architecture}}"], capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"recorded_on": platform, "instances": instances,
                               "predictions": predictions}, indent=2) + "\n")
    print(f"[reference] {len(predictions)} predictions from a {platform} server -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
