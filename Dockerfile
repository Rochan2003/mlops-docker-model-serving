# syntax=docker/dockerfile:1

# One Dockerfile with two targets, train and serve, built on the same base.
# docker compose build builds both, or: docker build --target serve -t iris-serve .

# Pinned by digest as well as tag, so a rebuild next month starts from the same image.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore
RUN useradd --create-home --uid 1000 app
WORKDIR /app


FROM base AS train

ENV TF_CPP_MIN_LOG_LEVEL=3
# Dependencies before code, so editing train.py does not reinstall TensorFlow.
COPY train/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
COPY train/train.py .

# The model is written to /models, which compose mounts as a named volume.
RUN mkdir /models && chown app:app /models
USER app
CMD ["python", "train.py", "--out", "/models"]


FROM base AS serve

COPY serve/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
COPY serve/ .

USER app
ENV MODEL_DIR=/models
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --start-interval=1s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8080/health', timeout=2)"]
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--worker-tmp-dir", "/dev/shm", \
     "--no-control-socket", "--access-logfile", "-", "app:create_app()"]
