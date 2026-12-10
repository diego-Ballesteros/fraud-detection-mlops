# The API image (docs/ROADMAP.md, section 5.6; ADR 0014 and ADR 0015).
#
# Two stages on the same base. The builder installs the locked environment with uv: the base
# dependencies and the `api` group, nothing from `dev` or `ml`. The final stage copies the
# environment and the code to the same path, /app, and runs uvicorn as a non-root user.
# No requirements.txt: the versions come from uv.lock and nowhere else (CLAUDE.md).

FROM python:3.11-slim AS builder

# uv at the version of the development machine (uv 0.13.1), copied from its official image.
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/

# The interpreter is the image's own Python 3.11: uv never downloads one. Bytecode is compiled
# here, because the final user cannot write into the environment and a cold start on Render's
# 0.1 CPU would otherwise compile it on every start.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Dependency layer: only the lock and the project metadata, so it is rebuilt only when they
# change, not when the code does.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --group api --no-install-project

# The project, installed editable under /app: settings.ROOT_DIR resolves to /app and
# ARTIFACT_PATH to /app/app/model/fraud_detection_pipeline.pkl. pyproject.toml declares
# readme = "README.md", and hatchling reads it to build the package metadata, so it comes too.
COPY README.md ./
COPY src/ src/
COPY app/ app/
RUN uv sync --locked --no-default-groups --group api


FROM python:3.11-slim AS runtime

# The OpenMP runtime. LightGBM's lib_lightgbm.so (wheel 4.7.0) declares NEEDED libgomp.so.1,
# the wheel does not bundle it and python:3.11-slim does not ship it: without it
# `import lightgbm`, and so the unpickling of the model, fails (ADR 0014, turn 6D note).
# Before the code, so this layer survives every commit.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# One thread per native pool. numpy's and scipy's OpenBLAS and the two libgomp (LightGBM's and
# scikit-learn's) each size themselves to the host's CPUs: the process had 48 threads on a
# 16-CPU host, for a service Render gives 0.1 CPU. With 1 it has 3. Fixed by the rule declared
# before measuring: at --cpus=0.1, its p95 latency was not above the unlimited one (ADR 0014,
# turn 7A note).
ENV OMP_NUM_THREADS=1

RUN useradd --system --user-group --uid 10001 --no-create-home --shell /usr/sbin/nologin app

# Same path as in the builder: the environment's scripts and the editable install point to
# /app. Owned by root and read-only for the app user.
COPY --from=builder /app /app

# The build, as /info and model_info report it. Declared after the copy so a new commit does
# not invalidate the layers above.
ARG GIT_SHA=unknown
ARG IMAGE_TAG=unknown
ENV GIT_SHA=${GIT_SHA} \
    IMAGE_TAG=${IMAGE_TAG} \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1

WORKDIR /app
USER app
EXPOSE 8000

# The image's Python, not curl, which the image does not have.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)"]

# Render injects the port in PORT; 8000 otherwise. `exec` replaces the shell, so uvicorn is
# PID 1 and receives the SIGTERM of `docker stop` and of a Render deploy.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
