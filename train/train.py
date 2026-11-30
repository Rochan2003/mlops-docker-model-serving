"""Trains the iris classifier and writes it out as a TFLite model plus metadata.

Usage: python train.py --out /models
"""

import argparse
import contextlib
import io
import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

SEED = 42
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def build_model(x_train):
    """A small dense network. The scaling is a layer, so it is saved inside the model."""
    scale = tf.keras.layers.Normalization()
    scale.adapt(x_train)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        scale,
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def tflite_accuracy(model_bytes, x, y):
    """Accuracy of the converted model, run with LiteRT exactly as the server runs it."""
    interpreter = Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    right = 0
    for row, label in zip(x, y):
        interpreter.set_tensor(input_index, row[np.newaxis].astype(np.float32))
        interpreter.invoke()
        right += int(np.argmax(interpreter.get_tensor(output_index)[0]) == label)
    return right / len(y)


def write_file(path, data):
    """Write to a temporary name and rename, so nothing ever reads half a file."""
    with open(path + ".tmp", "wb") as fh:
        fh.write(data)
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/models")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-accuracy", type=float,
                        default=float(os.environ.get("MIN_ACCURACY", "0.9")))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=SEED, stratify=iris.target)

    model = build_model(x_train.astype(np.float32))
    model.fit(x_train.astype(np.float32), y_train, epochs=args.epochs, batch_size=16, verbose=0)

    # The converter prints the whole model signature, which buries the lines that matter.
    with contextlib.redirect_stdout(io.StringIO()):
        model_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    accuracy = tflite_accuracy(model_bytes, x_test, y_test)
    print(f"[train] test accuracy {accuracy:.4f} on {len(y_test)} held out flowers")

    if accuracy < args.min_accuracy:
        print(f"[train] below the {args.min_accuracy} bar, nothing written")
        sys.exit(1)

    info = {
        "classes": [str(name) for name in iris.target_names],
        "features": FEATURES,
        "test_accuracy": round(accuracy, 4),
        "test_set": {"x": x_test.tolist(), "y": y_test.tolist()},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tensorflow": tf.__version__,
        "machine": platform.machine(),
    }
    os.makedirs(args.out, exist_ok=True)
    write_file(os.path.join(args.out, "model.tflite"), model_bytes)
    write_file(os.path.join(args.out, "model.json"), json.dumps(info, indent=2).encode())
    print(f"[train] wrote model.tflite ({len(model_bytes) / 1024:.1f} KB) and model.json to {args.out}")


if __name__ == "__main__":
    main()
