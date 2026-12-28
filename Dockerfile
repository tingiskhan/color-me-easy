# ColorMe Easy — multi-stage build.
#
# The repo layout is preserved under /app on purpose: storage/alembic.ini resolves
# script_location and prepend_sys_path relative to the working directory, so migrations only run
# from the repo root. Debian rather than Alpine because psycopg[binary] ships glibc
# wheels only.

FROM python:3.12-slim-bookworm AS builder

# Pinned to the uv that produced uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.7.15 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, from the manifests alone: this layer is rebuilt only when the lockfile or a
# member's dependency list changes, not on every source edit.
COPY pyproject.toml uv.lock ./
COPY backend/pyproject.toml backend/
COPY storage/pyproject.toml storage/
RUN uv sync --frozen --no-dev --no-install-workspace

# Then the sources, and install the workspace members themselves. --no-editable matters: uv
# installs workspace members as editable by default, which leaves .pth files pointing back at
# backend/ and storage/ — paths the runtime stage does not carry, so `import app` would fail.
COPY backend/ backend/
COPY storage/ storage/
COPY frontend/ frontend/
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim-bookworm AS runtime

# potrace is not optional: the FastAPI lifespan shells `potrace --version` and refuses to start
# without it, so a missing binary is a crash-looping pod rather than a failed request.
#
# potrace is GPL-2.0-or-later and the image is published, so its source ships next to the binary:
# deb-src comes from the same suites, which makes it the source of the exact version installed.
RUN sed -i 's/^Types: deb$/Types: deb deb-src/' /etc/apt/sources.list.d/debian.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends potrace ca-certificates \
 && mkdir -p /usr/share/doc/potrace/source \
 && (cd /usr/share/doc/potrace/source && apt-get source --download-only potrace) \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin colorme

# MALLOC_ARENA_MAX: glibc otherwise keeps a freed photo's memory in each request thread's own arena,
# so a handful of large uploads would add up to gigabytes that are never returned.
ENV PATH=/app/.venv/bin:$PATH \
    MALLOC_ARENA_MAX=2 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRONTEND_DIR=/app/frontend

WORKDIR /app

# The venv carries both members as installed packages (style examples included). Only two things
# are needed as files: the frontend, which FRONTEND_DIR points at, and storage/, which alembic.ini
# resolves its script_location against.
COPY --from=builder --chown=root:root /app/.venv /app/.venv
COPY --from=builder --chown=root:root /app/storage /app/storage
COPY --from=builder --chown=root:root /app/frontend /app/frontend
COPY LICENSE THIRD_PARTY_NOTICES.md /app/

USER 10001

EXPOSE 8000

# One worker: a conversion mostly waits on the model and the pod is capped at 2 CPUs. Starlette runs
# the endpoint in its threadpool, so concurrency comes from there, not from process count.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
