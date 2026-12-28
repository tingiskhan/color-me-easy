# ColorMe Easy — a uv workspace. Python members live under backend/; the frontend is static.
BACKEND := backend
STORAGE := storage
IMAGE := colorme-easy
TAG := $(shell git rev-parse --short HEAD)

.DEFAULT_GOAL := help
.PHONY: help install run test lint format check migrate revision image clean

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	 | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Sync the workspace virtualenv from uv.lock
	uv sync

run:  ## Serve on http://127.0.0.1:8000 with reload
	uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

test:  ## Run every member's test suite (backend needs the potrace binary)
	cd $(BACKEND) && uv run pytest -q
	cd $(STORAGE) && uv run pytest -q

lint:  ## Lint, type-check and check formatting without writing
	uv run ruff check .
	uv run ruff format --check .
	uv run ty check

format:  ## Apply formatting and safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

check: lint test  ## Everything CI runs

migrate:  ## Apply database migrations (needs COLORME_DATABASE_URL)
	uv run alembic -c $(STORAGE)/alembic.ini upgrade head

revision:  ## Autogenerate a migration: make revision m="what changed"
	uv run alembic -c $(STORAGE)/alembic.ini revision --autogenerate -m "$(m)"

# Published images are built by .github/workflows/ci.yml; this one is for trying a change locally.
image:  ## Build the container image locally: make image TAG=dev
	docker build -t $(IMAGE):$(TAG) .

clean:  ## Remove caches
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache $(BACKEND)/.pytest_cache $(BACKEND)/.ruff_cache \
	       $(STORAGE)/.pytest_cache $(STORAGE)/.ruff_cache
