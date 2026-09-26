# Retail Shelf AI Pipeline -- common tasks.
# Everything here works on Linux/macOS. Windows users: see README.md.

PY      ?= python3
VENV    ?= .venv
VPY     := $(VENV)/bin/python
VPIP    := $(VENV)/bin/pip
PORT    ?= 8000

.DEFAULT_GOAL := help
.PHONY: help setup models run run-micro stop status demo demo-api test test-all \
        lint clean docker-build docker-up docker-down zip

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup:  ## Create the virtualenv and install dependencies
	$(PY) -m venv $(VENV)
	$(VPIP) install --upgrade pip
	$(VPIP) install -r requirements-dev.txt
	@# ultralytics pulls the GUI build of OpenCV, which needs system libGL/libxcb.
	@# Both builds share the same cv2/ directory, so keep only the headless one.
	@$(VPY) -c "import cv2" >/dev/null 2>&1 || ( \
	  echo "Switching OpenCV to the headless build (no system GUI libraries needed)"; \
	  $(VPIP) uninstall -y -q opencv-python opencv-python-headless; \
	  $(VPIP) install -q --no-deps opencv-python-headless )
	@echo "Done. Next: make models"

models:  ## Download model weights into models/
	$(VPY) scripts/download_models.py

run:  ## Start the gateway in single-process mode (http://localhost:8000)
	./scripts/services.sh start gateway

run-micro:  ## Start gateway + detector + grouping as separate services
	./scripts/services.sh start micro

stop:  ## Stop every local service
	./scripts/services.sh stop

status:  ## Show which services are running
	./scripts/services.sh status

demo:  ## Run the pipeline over sample_data/input (no server needed)
	$(VPY) scripts/run_demo.py

demo-api:  ## Run the same demo through a running gateway's HTTP API
	$(VPY) scripts/run_demo.py --api http://localhost:$(PORT)

test:  ## Run the fast test suite (no models required)
	$(VPY) -m pytest tests/ -q

test-all:  ## Run every test, including model-backed integration tests
	RUN_INTEGRATION=1 $(VPY) -m pytest tests/ -q

docker-build:  ## Build the Docker image
	docker compose build

docker-up:  ## Run the microservice stack in Docker
	docker compose up --build

docker-down:  ## Stop and remove the Docker stack
	docker compose down

clean:  ## Remove caches and generated artefacts
	rm -rf .pytest_cache .run **/__pycache__ app/**/__pycache__ tests/__pycache__
	find . -name '__pycache__' -type d -not -path './.venv/*' -exec rm -rf {} + 2>/dev/null || true
	rm -f outputs/*.jpg
	@echo "Cleaned."

zip:  ## Build the submission archive in the parent directory
	./scripts/make_submission.sh
