"""Image decoding, validation, transport encoding and small shared helpers."""
from __future__ import annotations

import base64
import binascii
import io
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.common.errors import (
    ImageTooLargeError,
    InvalidImageError,
    InvalidParameterError,
    MissingImageError,
)

# Magic-number signatures for the formats we accept. Extension alone is never
# trusted -- the bytes have to agree.
_MAGIC = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"BM", "bmp"),
    (b"RIFF", "webp"),  # further checked below
)


def new_request_id() -> str:
    """Server-generated identifier; never derived from client input."""
    return uuid.uuid4().hex


def sniff_image_format(data: bytes) -> str | None:
    """Return a format name from the file's magic bytes, or ``None``."""
    if len(data) < 12:
        return None
    for magic, name in _MAGIC:
        if data.startswith(magic):
            if name == "webp" and data[8:12] != b"WEBP":
                continue
            return name
    return None


def validate_upload(
    data: bytes,
    filename: str | None,
    *,
    max_bytes: int,
    allowed_extensions: frozenset[str],
) -> str:
    """Validate an uploaded file. Returns the sniffed image format.

    Checks, in order: presence, size, extension, content magic bytes.
    """
    if not data:
        raise MissingImageError("No image data was received.")

    if len(data) > max_bytes:
        raise ImageTooLargeError(
            f"Image is {len(data) / 1048576:.1f} MB; the limit is "
            f"{max_bytes / 1048576:.1f} MB.",
            details={"size_bytes": len(data), "max_bytes": max_bytes},
        )

    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in allowed_extensions:
            raise InvalidImageError(
                f"Unsupported file extension '{suffix}'. Allowed: "
                f"{', '.join(sorted(allowed_extensions))}.",
            )

    fmt = sniff_image_format(data)
    if fmt is None:
        raise InvalidImageError(
            "Uploaded file is not a valid JPEG/PNG/BMP/WEBP image.",
        )
    return fmt


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes to a BGR ``uint8`` array."""
    try:
        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception as exc:  # pragma: no cover - cv2 rarely raises here
        raise InvalidImageError("Image could not be decoded.") from exc

    if image is None or image.size == 0:
        raise InvalidImageError("Image is corrupted or could not be decoded.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidImageError("Image must be a 3-channel colour image.")
    return image


def resize_to_max_dim(image: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is at most ``max_dim``.

    Returns the image and the scale factor applied (1.0 when untouched).
    Coordinates produced downstream are rescaled back by the caller so every
    bounding box in the API response is in *original* image pixels.
    """
    height, width = image.shape[:2]
    longest = max(height, width)
    if max_dim <= 0 or longest <= max_dim:
        return image, 1.0

    scale = max_dim / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA), scale


def encode_image_b64(image: np.ndarray, quality: int = 90) -> str:
    """Encode a BGR array as base64 JPEG for JSON transport between services.

    Keeping images inside the request body is what lets the services run on
    separate hosts: no shared filesystem and no hardcoded paths are involved.
    """
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise InvalidImageError("Image could not be encoded for transport.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def decode_image_b64(payload: str) -> np.ndarray:
    """Inverse of :func:`encode_image_b64`."""
    if not payload or not isinstance(payload, str):
        raise InvalidImageError("Field 'image_b64' is missing or not a string.")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("Field 'image_b64' is not valid base64.") from exc
    return decode_image(raw)


def clamp_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """Clamp a box to image bounds and return integer pixel coordinates."""
    xa, xb = sorted((float(x1), float(x2)))
    ya, yb = sorted((float(y1), float(y2)))
    xa = int(max(0, min(round(xa), width - 1)))
    ya = int(max(0, min(round(ya), height - 1)))
    xb = int(max(xa + 1, min(round(xb), width)))
    yb = int(max(ya + 1, min(round(yb), height)))
    return xa, ya, xb, yb


def crop_box(image: np.ndarray, bbox: dict[str, int]) -> np.ndarray:
    """Crop a detection box out of an image, clamped to bounds."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = clamp_box(bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"], width, height)
    return image[y1:y2, x1:x2]


def parse_float_param(
    raw: Any, name: str, *, low: float, high: float, default: float | None = None
) -> float | None:
    """Parse and range-check an optional numeric request parameter."""
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError(f"Parameter '{name}' must be a number.") from exc
    if not (low <= value <= high):
        raise InvalidParameterError(
            f"Parameter '{name}' must be between {low} and {high}, got {value}."
        )
    return value


def parse_bool_param(raw: Any, default: bool) -> bool:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def safe_output_name(request_id: str, suffix: str = ".jpg") -> str:
    """Build an output filename from a server-generated id only.

    Client input never reaches the filesystem, so path traversal is impossible
    by construction.
    """
    cleaned = "".join(ch for ch in request_id if ch.isalnum() or ch in "-_")[:64]
    if not cleaned:
        cleaned = new_request_id()
    return f"{cleaned}{suffix}"


def image_to_png_stream(image: np.ndarray) -> io.BytesIO:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise InvalidImageError("Image could not be encoded as PNG.")
    return io.BytesIO(buffer.tobytes())
