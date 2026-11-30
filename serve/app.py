"""Serves the iris model over HTTP. LiteRT runs the model, so TensorFlow is not installed here.

Run with: gunicorn --bind 0.0.0.0:8080 "app:create_app()"
"""

import json
import math
import os

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, render_template, request

MAX_INSTANCES = 100
USAGE = 'send JSON like {"instances": [[5.1, 3.5, 1.4, 0.2]]}'


class IrisModel:
    """The TFLite model plus the metadata train.py writes next to it."""

    def __init__(self, model_dir):
        with open(os.path.join(model_dir, "model.json")) as fh:
            self.info = json.load(fh)
        self.classes = self.info["classes"]
        self.interpreter = Interpreter(model_path=os.path.join(model_dir, "model.tflite"))
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        self.output_index = self.interpreter.get_output_details()[0]["index"]

    def predict(self, rows):
        predictions = []
        for row in rows:
            self.interpreter.set_tensor(self.input_index, np.array([row], dtype=np.float32))
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.output_index)[0]
            predictions.append({
                "class": self.classes[int(np.argmax(probs))],
                "probabilities": {c: round(float(p), 6) for c, p in zip(self.classes, probs)},
            })
        return predictions


def is_measurement(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def parse_instances(payload):
    """Pull the rows out of a request body, or raise ValueError saying what is wrong."""
    if not isinstance(payload, dict) or not isinstance(payload.get("instances"), list):
        raise ValueError(USAGE)
    rows = payload["instances"]
    if not 1 <= len(rows) <= MAX_INSTANCES:
        raise ValueError(f"send between 1 and {MAX_INSTANCES} instances")
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("each instance needs 4 numbers: sepal length, sepal width, "
                             "petal length and petal width in cm")
        if not all(is_measurement(value) for value in row):
            raise ValueError("measurements must be numbers of 0 or more")
    return rows


def create_app(model_dir=None):
    """Loads the model once at startup, so a missing model stops the server straight away."""
    model = IrisModel(model_dir or os.environ.get("MODEL_DIR", "/models"))
    app = Flask(__name__)

    @app.get("/")
    def page():
        return render_template("predict.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok", trained_at=model.info["trained_at"],
                       test_accuracy=model.info["test_accuracy"])

    @app.post("/predict")
    def predict():
        try:
            rows = parse_instances(request.get_json(silent=True))
        except ValueError as err:
            return jsonify(error=str(err)), 400
        return jsonify(predictions=model.predict(rows))

    return app
