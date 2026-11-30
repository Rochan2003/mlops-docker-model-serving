"""Tests for the serving app, run against the committed model in artifacts/."""

import json
from pathlib import Path

import pytest

from app import create_app

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@pytest.fixture(scope="module")
def info():
    return json.loads((ARTIFACTS / "model.json").read_text())


@pytest.fixture(scope="module")
def client():
    return create_app(str(ARTIFACTS)).test_client()


def predict(client, instances):
    return client.post("/predict", json={"instances": instances})


def test_health_reports_the_loaded_model(client, info):
    reply = client.get("/health")

    assert reply.status_code == 200
    assert reply.json["status"] == "ok"
    assert reply.json["test_accuracy"] == info["test_accuracy"]


def test_a_clear_setosa(client):
    reply = predict(client, [[5.1, 3.5, 1.4, 0.2]])

    assert reply.status_code == 200
    assert reply.json["predictions"][0]["class"] == "setosa"


def test_probabilities_add_up_to_one(client):
    probs = predict(client, [[6.7, 3.0, 5.2, 2.3]]).json["predictions"][0]["probabilities"]

    assert set(probs) == {"setosa", "versicolor", "virginica"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)


def test_a_batch_comes_back_in_order(client):
    rows = [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3], [5.1, 3.5, 1.4, 0.2]]
    classes = [p["class"] for p in predict(client, rows).json["predictions"]]

    assert classes == ["setosa", "virginica", "setosa"]


def test_served_accuracy_matches_training(client, info):
    """Raw measurements go in, and the scaling inside the model file gives the training result."""
    x, y = info["test_set"]["x"], info["test_set"]["y"]
    predicted = [info["classes"].index(p["class"]) for p in predict(client, x).json["predictions"]]
    served = sum(p == t for p, t in zip(predicted, y)) / len(y)

    assert round(served, 4) == info["test_accuracy"]


def test_the_page_loads(client):
    reply = client.get("/")

    assert reply.status_code == 200
    assert b'id="predictionForm"' in reply.data


@pytest.mark.parametrize("body", [
    {},
    {"instances": "5.1, 3.5, 1.4, 0.2"},
    {"instances": []},
    {"instances": [[5.1, 3.5, 1.4]]},
    {"instances": [[5.1, 3.5, 1.4, 0.2, 9.9]]},
    {"instances": [["5.1", 3.5, 1.4, 0.2]]},
    {"instances": [[True, 3.5, 1.4, 0.2]]},
    {"instances": [[-1.0, 3.5, 1.4, 0.2]]},
    {"instances": [[5.1, 3.5, 1.4, 0.2]] * 101},
])
def test_bad_requests_get_a_400(client, body):
    reply = client.post("/predict", json=body)

    assert reply.status_code == 400
    assert "error" in reply.json


@pytest.mark.parametrize("raw", ["not json", '{"instances": [[NaN, 3.5, 1.4, 0.2]]}'])
def test_unparseable_or_nan_input_gets_a_400(client, raw):
    reply = client.post("/predict", data=raw, content_type="application/json")

    assert reply.status_code == 400


def test_a_missing_model_stops_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(str(tmp_path))
