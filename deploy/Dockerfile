# One-bit streaming ASR service image.
#
# Build from the repository root:
#   podman build -f deploy/Dockerfile -t onebit-asr:local .
# or (docker)
#   docker build -f deploy/Dockerfile -t onebit-asr:local .
#
# The weight blobs are NOT baked into the image. Either mount them:
#   -v "$PWD/deploy/models:/app/deploy/models:ro"
# or fetch them after starting (requires network):
#   podman run --rm -v onebit-models:/app/deploy/models onebit-asr:local \
#       python scripts/fetch_models.py
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ONEBIT_AUDIO_DECODER=soundfile \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_DATASETS_DISABLE_PROGRESS_BARS=1 \
    TOKENIZERS_PARALLELISM=false

# No apt packages needed: the soundfile wheel bundles libsndfile, healthcheck
# uses Python urllib, and weight fetch uses urllib. This also keeps the image
# buildable in rootless user namespaces without subordinate UID ranges.

ARG PIP_EXTRA_INDEX_URL=
ENV PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}

WORKDIR /app

# Copy metadata first for layer caching, then source.
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY frontend ./frontend
COPY deploy ./deploy
COPY artifacts/lm ./artifacts/lm

RUN pip install --no-cache-dir -e ".[serve]"

EXPOSE 7860
VOLUME ["/app/deploy/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=3)" || exit 1

CMD ["python", "scripts/run_streaming_app.py", "--host", "0.0.0.0", "--port", "7860", "--device", "auto"]
