# Retail Shelf AI Pipeline -- one image, three roles.
#
# The gateway, detector and grouping services share a codebase, so they share
# an image; docker-compose selects the role via the command. Building once and
# running it three ways keeps the services genuinely independent without
# triplicating a multi-gigabyte ML layer.
#
# There is deliberately no `apt-get` step: opencv-python-headless needs no
# system OpenGL/GLib packages, and the healthcheck uses Python rather than
# curl. That keeps the image smaller and the build reproducible on hosts with
# restricted access to distribution mirrors.

FROM python:3.11-slim

# Optional: point pip at the PyTorch CPU wheel index to avoid pulling ~3 GB of
# CUDA libraries into a CPU-only image.
#   docker compose build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX=""

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_VERBOSE=False \
    # Ultralytics and matplotlib need writable config dirs for a non-root user.
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first: this layer is cached across code changes.
COPY requirements.txt .
RUN if [ -n "$TORCH_INDEX" ]; then \
        pip install --no-cache-dir -r requirements.txt --extra-index-url "$TORCH_INDEX"; \
    else \
        pip install --no-cache-dir -r requirements.txt; \
    fi \
 # Ultralytics depends on the GUI build of OpenCV, which needs libGL/libxcb.
 # Both OpenCV distributions install into the same cv2/ directory, so the two
 # cannot simply coexist: remove them and reinstall the headless build alone.
 # This is what lets the image skip apt entirely.
 && pip uninstall -y --quiet opencv-python opencv-python-headless \
 && pip install --no-cache-dir --no-deps opencv-python-headless==5.0.0.93 \
 && python -c "import cv2; print('opencv (headless):', cv2.__version__)"

# Model weights next: also cached, and baked into the image so starting a
# container needs no network access at all.
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py

# Application code last: the layer that actually changes.
COPY app/ app/
COPY web/ web/
COPY scripts/ scripts/
COPY sample_data/input/ sample_data/input/

RUN mkdir -p outputs sample_data/output \
 && useradd --create-home --uid 10001 appuser \
 && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Python-based healthcheck: no curl, therefore no apt.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request,sys; \
sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health', timeout=5).status==200 else sys.exit(1)"]

# Default role: the gateway in single-process mode.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", \
     "--workers", "1", "--threads", "4", "--worker-class", "gthread", \
     "--timeout", "180", "--graceful-timeout", "30", \
     "--access-logfile", "-", "--error-logfile", "-", \
     "app.gateway.app:create_app()"]
