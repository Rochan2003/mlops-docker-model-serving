"""Checks that the committed measurements back up what the README says."""

import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def m():
    return json.loads((ROOT / "evidence" / "measurements.json").read_text())


def test_every_timing_was_repeated(m):
    for section in ("rebuild_after_code_change_s", "up_to_first_answer_s"):
        for entry in m[section].values():
            assert len(entry["runs"]) == m["runs"] >= 3
            assert entry["median"] == round(statistics.median(entry["runs"]), 2)


def test_serving_image_is_a_fraction_of_the_course_image(m):
    sizes = m["image_size"]
    for field in ("disk_mb", "download_mb"):
        assert sizes["serve"][field] < 0.2 * sizes["course"][field]


def test_dropping_tensorflow_saves_more_than_the_slim_base(m):
    sizes = {k: v["disk_mb"] for k, v in m["image_size"].items()}
    slim_base_saving = sizes["course"] - sizes["course_slim_base"]
    tensorflow_saving = sizes["course_slim_base"] - sizes["serve"]

    assert tensorflow_saving > slim_base_saving > 0


def test_layer_order_alone_makes_rebuilds_fast(m):
    """Same image, only the COPY moved below the install. No run overlaps."""
    rebuild = m["rebuild_after_code_change_s"]

    assert max(rebuild["course_deps_first"]["runs"]) < min(rebuild["course"]["runs"])
    assert rebuild["course_deps_first"]["median"] < 0.1 * rebuild["course"]["median"]


def test_installing_at_build_time_makes_startup_fast(m):
    up = m["up_to_first_answer_s"]

    assert max(up["serve"]["runs"]) < min(up["course"]["runs"])


def test_reference_predictions_cover_the_held_out_flowers():
    info = json.loads((ROOT / "artifacts" / "model.json").read_text())
    ref = json.loads((ROOT / "artifacts" / "reference-predictions.json").read_text())

    assert ref["instances"][:len(info["test_set"]["x"])] == info["test_set"]["x"]
    assert len(ref["predictions"]) == len(ref["instances"])
    assert ref["recorded_on"] == "linux/arm64"
