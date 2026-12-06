# Team Foxtrot: the whole application (website, API, worker, YOLO) in one image.
# Build and run with "docker compose up --build"; see DOCKER.md.

# ---- 0. Optional pip download cache (empty unless the build is given one) ----
# A computer that already installed Foxtrot without Docker can reuse those downloads:
#   docker buildx build --build-context pip-cache=$HOME/.cache/pip -t foxtrot-local:0.9.0 .
FROM scratch AS pip-cache

# ---- 1. Build the browser interface (Node is not needed in the final image) ----
FROM node:22.17.0-slim AS interface
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# vite.config.mjs writes into ../src/foxtrot/api/static
RUN npm run build

# ---- 2. The application ----
FROM python:3.14.4-slim

# System libraries: OpenCV needs libGL, glib and xcb; DVC imports need git.
# Debian packages are fetched over HTTPS and retried if a mirror is busy.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
 && apt-get -o Acquire::Retries=5 update \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends git libgl1 libglib2.0-0 libxcb1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    FOXTROT_IN_CONTAINER=1

WORKDIR /app

# Dependencies first, from the same hash-checked lock as a normal install. This layer
# is large (PyTorch with CUDA) and is reused until requirements.txt changes.
COPY requirements.txt ./
# Downloads go to a cache that is not part of the image: Docker's own build cache (so a
# rebuild after a lock change downloads only what changed), or the optional pip-cache above.
# Some packages are built from source and need the locked setuptools first (hash-checked
# with the same lines of the lock), because the slim Python image does not include it.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,from=pip-cache,target=/pip-seed,rw \
    if [ -n "$(ls -A /pip-seed)" ]; then export PIP_CACHE_DIR=/pip-seed; fi \
 && sed 's/\r$//' requirements.txt | awk '/^setuptools==/{p=1} p{print} p && !/\\$/{exit}' > /tmp/setuptools.txt \
 && pip install --require-hashes -r /tmp/setuptools.txt \
 && pip install --require-hashes --no-build-isolation -r requirements.txt \
 && rm /tmp/setuptools.txt

# The application itself, kept as a source tree: the website runs the original generator in src/.
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN rm -rf src/foxtrot/api/static
COPY --from=interface /build/src/foxtrot/api/static/ ./src/foxtrot/api/static/
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .

# Run as an ordinary user. /workspace holds all data and must be private to that user.
RUN useradd --create-home --uid 1000 foxtrot \
 && install -d -o foxtrot -g foxtrot -m 700 /workspace \
 && mkdir -p /app/data/raw /data/import
USER foxtrot

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('FOXTROT_PORT', '8765'), timeout=4)"

CMD ["foxtrot", "--workspace", "/workspace", "--pipeline-adapter", "ultralytics", "--no-browser"]
