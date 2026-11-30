"""Checks a running server from outside: health, the held out flowers, and a bad request.

Usage: python smoke_test.py http://server:8080
"""

import json
import sys
import urllib.error
import urllib.request

MODEL_INFO = "/models/model.json"


def call(url, body=None):
    """GET, or POST when there is a body. Returns the status code and the JSON reply."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


def main(base):
    with open(MODEL_INFO) as fh:
        info = json.load(fh)
    checks = []

    status, health = call(f"{base}/health")
    checks.append(("health endpoint answers", status == 200 and health.get("status") == "ok"))

    x, y = info["test_set"]["x"], info["test_set"]["y"]
    status, reply = call(f"{base}/predict", {"instances": x})
    predicted = [info["classes"].index(p["class"]) for p in reply.get("predictions", [])]
    served = sum(p == t for p, t in zip(predicted, y)) / len(y)
    checks.append((f"accuracy through the API {served:.4f}, at training {info['test_accuracy']:.4f}",
                   status == 200 and round(served, 4) == info["test_accuracy"]))

    status, _ = call(f"{base}/predict", {"instances": [[5.1, 3.5, 1.4]]})
    checks.append(("a request with 3 numbers instead of 4 gets a 400", status == 400))

    for name, ok in checks:
        print(f"[smoke] {'PASS' if ok else 'FAIL'}  {name}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080")
