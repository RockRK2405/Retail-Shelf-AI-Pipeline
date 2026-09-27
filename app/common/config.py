"""Central configuration.

Every tunable is an environment variable with a safe default so the project
runs out of the box on a CPU-only laptop. Nothing here is a hardcoded path
used for client/server communication -- these are server-side *storage*
locations only, never accepted from or exposed to a client.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional, purely a developer convenience
    from dotenv import load_dotenv

    load_dotenv(override=False)
except Exception:  # pragma: no cover - dotenv is optional
    pass

# Repository root, derived from this file's location (not user input).
BASE_DIR = Path(__file__).resolve().parents[2]


def _env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    return default if value is None or value == "" else value


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env_str(key, str(default)))
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(float(_env_str(key, str(default))))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    return _env_str(key, "1" if default else "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@dataclass(frozen=True)
class Settings:
    """Immutable, process-wide settings snapshot."""

    # --- pipeline topology -------------------------------------------------
    # "inproc": gateway loads detector + grouper in-process (lowest latency).
    # "http":   gateway calls the detector/grouping microservices over HTTP.
    pipeline_mode: str = field(default_factory=lambda: _env_str("PIPELINE_MODE", "inproc").lower())
    detector_url: str = field(default_factory=lambda: _env_str("DETECTOR_URL", "http://127.0.0.1:8001"))
    grouping_url: str = field(default_factory=lambda: _env_str("GROUPING_URL", "http://127.0.0.1:8002"))
    service_timeout_s: float = field(default_factory=lambda: _env_float("SERVICE_TIMEOUT_S", 120.0))

    # --- detection ---------------------------------------------------------
    detector_backend: str = field(default_factory=lambda: _env_str("DETECTOR_BACKEND", "yoloe").lower())
    detector_weights: str = field(default_factory=lambda: _env_str("DETECTOR_WEIGHTS", "yoloe-11s-seg-pf.pt"))
    detection_confidence: float = field(default_factory=lambda: _env_float("DETECTION_CONFIDENCE", 0.05))
    detection_iou: float = field(default_factory=lambda: _env_float("DETECTION_IOU", 0.45))
    detection_imgsz: int = field(default_factory=lambda: _env_int("DETECTION_IMGSZ", 960))
    detection_max_det: int = field(default_factory=lambda: _env_int("DETECTION_MAX_DET", 600))
    detection_min_box_frac: float = field(default_factory=lambda: _env_float("DETECTION_MIN_BOX_FRAC", 0.0008))

    # --- grouping ----------------------------------------------------------
    grouping_threshold: float = field(default_factory=lambda: _env_float("GROUPING_THRESHOLD", 0.72))
    embedding_weights: str = field(default_factory=lambda: _env_str("EMBEDDING_WEIGHTS", "yolo11n-cls.pt"))
    embedding_batch_size: int = field(default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 32))
    w_embedding: float = field(default_factory=lambda: _env_float("W_EMBEDDING", 0.55))
    w_color: float = field(default_factory=lambda: _env_float("W_COLOR", 0.45))
    w_ocr: float = field(default_factory=lambda: _env_float("W_OCR", 0.60))
    ocr_enabled: bool = field(default_factory=lambda: _env_bool("OCR_ENABLED", True))
    ocr_min_conf: float = field(default_factory=lambda: _env_float("OCR_MIN_CONF", 0.55))
    # A brand name is only put on a group when the reads backing it are this
    # confident. Deliberately stricter than OCR_MIN_CONF: a wrong brand name is
    # far worse than a generic "group_003".
    ocr_label_min_conf: float = field(default_factory=lambda: _env_float("OCR_LABEL_MIN_CONF", 0.80))
    ocr_max_crops: int = field(default_factory=lambda: _env_int("OCR_MAX_CROPS", 120))
    ocr_label_min_support: int = field(default_factory=lambda: _env_int("OCR_LABEL_MIN_SUPPORT", 2))
    ocr_samples_per_group: int = field(default_factory=lambda: _env_int("OCR_SAMPLES_PER_GROUP", 3))
    # Largest share of text-bearing clusters a single token may span and still
    # be allowed to merge them. Guards against a word common to the whole
    # category (a flavour like "ranch" or "italian") fusing unrelated brands.
    # Raise it towards 1.0 on single-brand aisles; see docs/technical_report.md.
    ocr_merge_max_cluster_share: float = field(
        default_factory=lambda: _env_float("OCR_MERGE_MAX_CLUSTER_SHARE", 0.75)
    )

    # --- runtime -----------------------------------------------------------
    device: str = field(default_factory=lambda: _env_str("DEVICE", "cpu").lower())
    torch_threads: int = field(default_factory=lambda: _env_int("TORCH_THREADS", 0))
    max_image_size_mb: float = field(default_factory=lambda: _env_float("MAX_IMAGE_SIZE_MB", 15.0))
    max_image_dim: int = field(default_factory=lambda: _env_int("MAX_IMAGE_DIM", 1600))
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO").upper())
    log_json: bool = field(default_factory=lambda: _env_bool("LOG_JSON", False))
    debug_errors: bool = field(default_factory=lambda: _env_bool("DEBUG_ERRORS", False))

    # --- storage (server-side only) ----------------------------------------
    output_dir: Path = field(default_factory=lambda: Path(_env_str("OUTPUT_DIR", str(BASE_DIR / "outputs"))).resolve())
    model_dir: Path = field(default_factory=lambda: Path(_env_str("MODEL_DIR", str(BASE_DIR / "models"))).resolve())
    output_retention: int = field(default_factory=lambda: _env_int("OUTPUT_RETENTION", 200))

    @property
    def allowed_extensions(self) -> frozenset[str]:
        return frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_size_mb * 1024 * 1024)

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings


def reset_settings_cache() -> None:
    """Testing hook: force re-reading the environment."""
    global _settings
    _settings = None
