import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serve"))


def docker_running():
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def pytest_collection_modifyitems(config, items):
    docker_tests = [item for item in items if "docker" in item.keywords]
    if docker_tests and not docker_running():
        for item in docker_tests:
            item.add_marker(pytest.mark.skip(reason="Docker is not running"))
