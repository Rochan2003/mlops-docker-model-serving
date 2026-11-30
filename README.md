# Training and Serving a Model with Docker

IE 7374 MLOps, Lab Assignment 5

Based on the [Docker lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab2)
from the course repo, with the changes listed below.

Trains an iris classifier in one container and serves it from a second, much
smaller one, with each change to the containers measured against the course setup
instead of assumed.

## What is in each image

| Image | What it has | Size on disk | When it runs |
|---|---|---|---|
| `iris-train` | TensorFlow 2.21, scikit-learn, LiteRT | 1,982 MB | Once per training run, then exits |
| `iris-serve` | LiteRT, Flask, gunicorn, no TensorFlow | 274 MB | The whole time the model is served |

Both are built from one `Dockerfile` with two targets on a shared base image, which
is pinned by digest, and both run as an ordinary user (uid 1000) rather than root.

## How the containers run

```
docker compose up --build --wait server
        |
     trainer      trains, checks the converted model with LiteRT, writes
        |         model.tflite to a volume (exits 1 if accuracy is below 0.9)
        |
     server       starts only if the trainer exited 0, loads model.tflite,
        |         healthy once /health answers, published on port 8000
        |
   smoke-test     optional, checks the server from a separate container
```

Defined in `docker-compose.yml`. The model is handed from the trainer to the server
through a named volume, and the server never needs TensorFlow to run it.

## Results

![What the changes to the containers save](evidence/comparison.png)

| | Course setup | This repo |
|---|---|---|
| Serving image, size on disk | 2,913 MB | 274 MB |
| Serving image, download size | 1,026 MB | 81 MB |
| Rebuild after a one line code change | 56.9 s (56.8 to 58.1) | 0.45 s (0.39 to 0.46) |
| `docker compose up` to the first answer | 59.3 s (58.3 to 60.8) | 4.62 s (4.11 to 4.68) |

Median of 3 runs with the range in brackets, on an Apple Silicon Mac with Docker
29.5.2. `baseline/` holds the course lab's Docker files unchanged, and
`scripts/measure.py` measures both setups the same way.

Most of the size was TensorFlow. Built with only the slim base image swapped in, the
course image is 1,937 MB, so the base image accounts for 976 MB. Leaving TensorFlow,
and scikit-learn which only training uses, out of the serving image saves another
1,663 MB.

The startup difference is downloads. The course compose file installs the
requirements when each container starts, which is handy while editing because
`src/` is mounted in, but it means every `docker compose up` downloads TensorFlow
twice. Here the packages are installed when the image is built.

## The thing I did not expect

I assumed the smaller image was what made rebuilds fast. It was not.

| Setup | Rebuild after a one line code change |
|---|---|
| Course setup | 56.9 s |
| Course setup with one line moved | 0.41 s |
| This repo | 0.45 s |

Moving one line in the course Dockerfile, so the app is copied after `pip install`
instead of before it, took rebuilds from 56.9 s to 0.41 s with TensorFlow still in
the image. That is the same as this repo, within noise.

Docker caches each layer, and a changed file invalidates every layer after the one
that copies it in. With the app copied first, changing one line of it reinstalls
every package. With it copied last, only that last layer is rebuilt, however big the
packages above it are.

So the order of the instructions decides the rebuild time, and the size of the image
hardly matters for it. Size matters for downloads and startup instead, which is
where the smaller serving image pays off.

## Prerequisites

| Requirement | Version used |
|---|---|
| Docker Desktop | 4.76.0 (Engine 29.5.2, Compose v5.1.4) |
| Python, only for the tests and the measurements | 3.12 |

Everything else runs inside the containers. No GPU, no cloud account and no
credentials are needed. The first build downloads roughly 500 MB, mostly TensorFlow
for the training image.

## Setup

```bash
git clone <this-repo-url>
cd mlops-docker-model-serving

# Only needed for the tests and the measurements, not to run it
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Docker Desktop needs to be running, and port 8000 needs to be free.

## Running it

```bash
docker compose up --build --wait server
```

This builds both images, trains the model, and starts the server once training has
succeeded. The first build took about a minute on my connection. Then open
http://localhost:8000.

## What a successful run looks like

```
 Image iris-train:latest Built
 Image iris-serve:latest Built
 ...
 Container iris-trainer-1 Exited
 Container iris-server-1 Healthy
```

Four things should be true afterwards:

- `docker compose ps -a` shows the trainer as `Exited (0)` and the server as `healthy`
- `docker compose logs trainer` shows `[train] test accuracy 0.9667 on 30 held out
  flowers` and `wrote model.tflite`
- `curl localhost:8000/health` returns `"status":"ok"` with the same test accuracy
- the page at http://localhost:8000 gives a prediction like this one

<img src="evidence/screenshots/web-page.png" alt="The page after predicting virginica" width="360">

Checking the server from a separate container:

```bash
docker compose run --rm --no-deps smoke-test
```

```
[smoke] PASS  health endpoint answers
[smoke] PASS  accuracy through the API 0.9667, at training 0.9667
[smoke] PASS  a request with 3 numbers instead of 4 gets a 400
```

The accuracy can come out slightly differently on another machine, since training is
only exactly repeatable on the same one. The smoke test compares the API against
whatever that run's training measured, so it passes either way.

Stopping everything and deleting the model volume:

```bash
docker compose down -v
```

## Calling the API

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"instances": [[5.1, 3.5, 1.4, 0.2], [6.0, 2.7, 5.1, 1.6]]}'
```

`instances` takes up to 100 flowers, each as sepal length, sepal width, petal length
and petal width in cm. Each prediction comes back with the class and all three
probabilities, and anything malformed gets a 400 with a message saying what is
wrong. Real replies are in `evidence/api-examples.txt`.

## Running the tests

```bash
docker compose build
pytest -v
```

34 tests, covering the app against the committed model, the built images and a
running container, and the committed measurements. They include that accuracy
through the API matches accuracy at training, and that training twice gives a byte
for byte identical model file. The container tests are skipped if Docker is not
running.

## Measuring it yourself

```bash
python scripts/measure.py --runs 3
python scripts/report.py
```

This took 7 to 12 minutes on my machine, most of it the course setup downloading
TensorFlow. It builds the course image from `baseline/`, plus two copies with one
change each, in temporary folders, so nothing in the repo is edited. The course
setup's times are mostly download time, so they depend on the network.

## CI

`.github/workflows/ci.yml` runs on every push. One job runs the 24 tests that do not
need Docker against the committed model. The other builds both images on an x86
runner, trains, starts the server once training succeeds, runs the smoke test from a
separate container, and then runs the container tests. One of those serves the
committed model, which was trained on my Mac, and checks that every prediction
matches the ones recorded there on arm64, class for class and within 0.00001 on each
probability. Image sizes go in the job summary and the compose logs are uploaded as
an artifact.

## Evidence

| File | What it is |
|---|---|
| `evidence/compose-run.log` | A clean run: build, train, serve, smoke test and the container logs |
| `evidence/test-run.txt` | Output of `pytest -v` |
| `evidence/api-examples.txt` | curl requests and replies, plus the user, read only and no TensorFlow checks |
| `evidence/measurements.json` | Every timing run and image size |
| `evidence/measure-log.txt` | Output of `scripts/measure.py` |
| `evidence/comparison.png` | The chart above |
| `evidence/images.txt` | The built images and their sizes |
| `evidence/screenshots/web-page.png` | The page after a prediction |
| `artifacts/` | The trained model, its metadata, and the predictions recorded on arm64 |

## What I changed from the original lab

The original trains a small Keras model on iris during `docker build`, copies it into
a second stage that serves it with Flask, and has a compose file that runs training
and serving as two containers sharing a volume.

| Change | What it does |
|---|---|
| **Separate train and serve images** | One Dockerfile with two targets on a shared base. Training has TensorFlow, serving does not |
| **LiteRT for serving** | The model is converted to TFLite after training and the server runs it with LiteRT |
| **Scaling inside the model** | Feature scaling is a Normalization layer, so the model file takes raw measurements in cm |
| **Dependencies installed before the code is copied** | A code change only rebuilds the last layer |
| **Installed at build time** | `docker compose up` downloads nothing, so the server answers in under 5 seconds |
| **Health check and start order** | The server only starts if training succeeded, and the smoke test only once the server is healthy |
| **Accuracy bar** | Below 0.9 test accuracy the trainer exits 1 and writes nothing, so a bad model is never served |
| **Locked down server** | Runs as uid 1000 with a read only filesystem, no Linux capabilities and no privilege escalation |
| **Pinned, trimmed builds** | Base image pinned by digest, every package pinned, and `.dockerignore` sends only `train/` and `serve/` to the build |
| **An API** | gunicorn instead of the Flask development server. `POST /predict` takes a batch and returns probabilities, and the page uses it to show the model's confidence |
| **Tests** | 34 of them, including the arm64 and x86 prediction check |
| **CI** | GitHub Actions building the images, running the containers and running the tests on x86 |
| **Measurements and committed evidence** | Size, rebuild and startup measured for both setups, plus run logs, API examples and a screenshot |

## Things that caught me out

**`docker compose run` started the trainer again.** My first smoke test retrained the
model while the server was still serving the old one, because `run` starts the
service's dependencies too. Training is repeatable here so it still passed, but it
was not testing what was actually being served. `--no-deps` fixed it.

**Docker Desktop's image sizes include the compressed layers too.** `docker image ls`
showed 377 MB for the serving image, because its DISK USAGE column counts the
compressed layers as well as the unpacked files. I measured inside each container
with `du` instead, which gives the same number on any storage driver, and gzipped
the layers separately for the download size.

**My first size measurement undercounted my own images.** `du` ran as the container's
normal user and could not read a few root only folders, while the course image runs
as root. It was only 20 KB, but it was in my favour, so the measurement now runs as
root.

**gunicorn 27 tried to write to the read only filesystem.** It creates a control
socket in the home directory by default, which logged an error once the filesystem
was read only. The server does not use it, so it is turned off with
`--no-control-socket`.

## Layout

```
Dockerfile                  train and serve targets on one pinned base
docker-compose.yml          trainer, server and smoke test
.dockerignore               only train/ and serve/ go into the build
train/train.py              trains, checks accuracy with LiteRT, writes the model
serve/app.py                the Flask app, run by gunicorn
serve/smoke_test.py         checks a running server from outside
serve/templates/, static/   the page and flower pictures from the course lab
scripts/measure.py          measures the course setup and this one
scripts/report.py           draws the chart
scripts/reference.py        records predictions to compare other machines against
tests/                      app, container and evidence tests
baseline/                   the course lab's Docker files, unchanged, for the comparison
artifacts/                  the trained model and the reference predictions
evidence/                   measurements, chart, logs and screenshot
```

## Limitations

- Measured on one Mac. The course setup's times are mostly download time, so they
  would be different on another network
- Iris is tiny, so the image sizes are all runtime and almost no model
- Images are built for whichever machine runs the build. The arm64 and x86 check
  works by building on both, not by publishing one multi-architecture image
- Two gunicorn workers and no load testing
