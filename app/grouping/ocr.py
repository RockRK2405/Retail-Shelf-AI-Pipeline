"""Optional OCR over product crops.

OCR is the only component that can supply *evidence* for an actual brand name,
so it is what lets a group be labelled "Bournvita" instead of "group_001".
It is strictly optional: if the engine is missing or fails, the pipeline logs
it and carries on with visual grouping alone.

The engine is RapidOCR (PP-OCR models shipped inside the wheel), chosen
because it runs on ONNX Runtime on CPU and needs no model download at runtime.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.common.config import Settings, get_settings
from app.common.logging import get_logger

logger = get_logger(__name__)

# Words that appear on packaging and shelf furniture everywhere and carry no
# brand signal. Three kinds:
#
#  * generic packaging copy ("premium", "quality", "net wt")
#  * units and pack descriptors ("kg", "ml", "pack", "size")
#  * PROMOTIONAL AND PRICE-TAG TEXT ("sale", "offer", "gratis")
#
# The third group matters more than it looks. Shelf-edge price tags land inside
# product crops, and on a promotional shelf *every* crop reads the same word.
# Left in, "SALE" corroborates itself across twenty facings and gets promoted to
# a brand name -- observed on a US bacon aisle where 21 packs were labelled
# "SALE". These words are dropped before any matching or naming happens.
_STOPWORDS = frozenset(
    {
        # packaging copy / units / pack descriptors
        "new", "pcs", "pack", "packs", "size", "extra", "kg", "ml", "gm", "gr", "mg",
        "ltr", "litre", "liter", "oz", "lb", "count", "ct", "japan", "quality",
        "made", "in", "of", "the", "and", "for", "with", "rs", "our", "big",
        "large", "small", "medium", "xl", "xxl", "baby", "diapers", "diaper",
        "pants", "tape", "super", "value", "best", "premium", "net", "wt", "no",
        "up", "to", "per", "each", "original", "natural", "classic", "regular",
        # promotional / price-tag text
        "sale", "sales", "save", "saver", "offer", "offers", "special", "deal",
        "deals", "discount", "promo", "free", "gratis", "off", "mrp", "price",
        "prices", "buy", "get", "any", "now", "only", "was", "bonus", "combo",
        "limited", "low", "more", "less", "than", "shop", "local", "cut", "temporary",
        "member", "purchase", "every", "upon", "stamp", "reg", "gift", "one", "two",
    }
)

# Keeps brand tokens that contain an internal dot or ampersand intact, so
# "GOO.N" and "H&S" survive normalisation as single tokens.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.&][a-z0-9]+)*")

# Long side an OCR crop is downscaled to before recognition.
_OCR_MAX_SIDE = int(os.getenv("OCR_MAX_SIDE", "384"))

# Longest side the OCR text detector resizes its input to.
_OCR_DET_SIDE = int(os.getenv("OCR_DET_SIDE", "320"))


def _ocr_workers() -> int:
    """Number of parallel OCR readers (defaults to the core count, capped)."""
    try:
        configured = int(os.getenv("OCR_WORKERS", "0"))
    except ValueError:
        configured = 0
    if configured > 0:
        return min(configured, 8)
    return max(1, min(4, (os.cpu_count() or 2)))


def normalise_text(raw: str) -> list[str]:
    """Lowercase, strip punctuation and drop non-brand tokens."""
    if not raw:
        return []
    tokens = _TOKEN_RE.findall(raw.lower())
    return [
        t
        for t in tokens
        if len(t) >= 3
        and t not in _STOPWORDS
        and not _is_stopword_compound(t)
        and not t.replace(".", "").replace("&", "").isdigit()
    ]


@dataclass
class OcrRecord:
    """OCR outcome for a single crop."""

    tokens: list[str] = field(default_factory=list)
    raw_text: str = ""
    confidence: float = 0.0

    @property
    def has_text(self) -> bool:
        return bool(self.tokens)


class OcrEngine:
    """Thin, fail-safe wrapper around RapidOCR."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._readers: list[Any] = []
        self._pool: ThreadPoolExecutor | None = None
        self._slots: Any = None
        self.available = False
        self.engine_name = "none"
        self.workers = _ocr_workers()
        if self.settings.ocr_enabled:
            self._load()
        else:
            logger.info("OCR disabled by configuration")

    def _load(self) -> None:
        """Build a small pool of readers.

        A ``RapidOCR`` instance is not thread-safe, so rather than serialising
        every crop behind one lock we hold ``workers`` independent readers and
        hand one to each thread. ONNX Runtime releases the GIL during inference,
        so this scales close to linearly with cores and is the single biggest
        latency win in the grouping stage.
        """
        try:
            from rapidocr_onnxruntime import RapidOCR

            t0 = time.perf_counter()
            # det_limit_side_len=320 and no angle classifier halve per-crop
            # latency with no measurable loss of brand text (benchmarked on the
            # sample shelves: 257ms -> 129ms per crop, identical output).
            # One ONNX thread per reader: N readers x 1 thread saturates the
            # cores exactly once. Letting each reader spawn its own full thread
            # pool oversubscribes the CPU and is measurably slower.
            options = {
                "det_limit_side_len": _OCR_DET_SIDE,
                "use_cls": False,
                "intra_op_num_threads": 1,
            }
            try:
                self._readers = [RapidOCR(**options) for _ in range(self.workers)]
            except TypeError:
                # Older RapidOCR builds do not accept intra_op_num_threads.
                options.pop("intra_op_num_threads")
                self._readers = [RapidOCR(**options) for _ in range(self.workers)]
            self._slots = __import__("queue").Queue()
            for reader in self._readers:
                self._slots.put(reader)
            self._pool = ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="ocr"
            )
            self.available = True
            self.engine_name = "rapidocr-onnxruntime"
            logger.info(
                "OCR engine loaded",
                extra={
                    "engine": self.engine_name,
                    "workers": self.workers,
                    "load_ms": round((time.perf_counter() - t0) * 1000, 1),
                },
            )
        except Exception as exc:
            self.available = False
            logger.warning("OCR unavailable, continuing without it: %s", exc)

    def read_crops(self, crops: list[np.ndarray]) -> list[OcrRecord]:
        """Run OCR over crops, returning one record each.

        Returns empty records (never raises) when OCR is off or fails. Only the
        first ``OCR_MAX_CROPS`` crops are read so a 300-facing shelf photo
        cannot blow the latency budget.
        """
        records = [OcrRecord() for _ in crops]
        if not self.available or self._pool is None or not crops:
            return records

        budget = min(len(crops), max(0, self.settings.ocr_max_crops))
        indices = [
            i
            for i in range(budget)
            if crops[i].size and min(crops[i].shape[:2]) >= 24
        ]
        if not indices:
            return records

        for index, record in zip(indices, self._pool.map(
            lambda i: self._read_one(crops[i]), indices
        )):
            records[index] = record
        return records

    def _read_one(self, crop: np.ndarray) -> OcrRecord:
        """Read one crop using a reader borrowed from the pool."""
        reader = self._slots.get()
        try:
            result, _ = reader(self._prepare(crop))
            return self._to_record(result)
        except Exception:
            logger.debug("OCR failed on a crop", exc_info=True)
            return OcrRecord()
        finally:
            self._slots.put(reader)

    def _prepare(self, crop: np.ndarray) -> np.ndarray:
        """Upscale small crops -- OCR accuracy collapses below ~64 px."""
        height, width = crop.shape[:2]
        longest, shortest = max(height, width), min(height, width)

        # Cap the long side: OCR cost grows with pixel count and brand text on
        # a pack is perfectly legible at this size.
        if longest > _OCR_MAX_SIDE:
            scale = _OCR_MAX_SIDE / float(longest)
            return cv2.resize(
                crop,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        # Upscale tiny crops: recognition accuracy collapses below ~96 px.
        if shortest < 96:
            scale = min(3.0, 96.0 / max(shortest, 1))
            return cv2.resize(
                crop,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_CUBIC,
            )
        return crop

    def _to_record(self, result: Any) -> OcrRecord:
        if not result:
            return OcrRecord()
        tokens: list[str] = []
        pieces: list[str] = []
        confidences: list[float] = []
        for item in result:
            try:
                text, score = str(item[1]), float(item[2])
            except (IndexError, TypeError, ValueError):
                continue
            if score < self.settings.ocr_min_conf:
                continue
            pieces.append(text)
            confidences.append(score)
            tokens.extend(normalise_text(text))
        # Deduplicate while keeping order.
        seen: set[str] = set()
        unique = [t for t in tokens if not (t in seen or seen.add(t))]
        return OcrRecord(
            tokens=unique,
            raw_text=" ".join(pieces)[:200],
            confidence=round(float(np.mean(confidences)), 3) if confidences else 0.0,
        )


def text_similarity(a: list[str], b: list[str]) -> float:
    """Weighted Jaccard overlap between two token sets.

    Returns ``0.0`` when either side has no tokens, so OCR can only ever *add*
    evidence -- never penalise a pair just because one crop was unreadable.
    """
    if not a or not b:
        return 0.0
    set_a, set_b = set(a), set(b)
    intersection = set_a & set_b
    if not intersection:
        return 0.0
    return len(intersection) / float(min(len(set_a), len(set_b)))


def _is_stopword_compound(token: str) -> bool:
    """Is this token two stopwords run together?

    OCR frequently emits shelf-tag phrases as a single token because the words
    are set tight or on separate lines: "Price Cut" comes back as ``pricecut``,
    "Low Price" as ``lowprice``. Listing every concatenation is hopeless, so
    split the token instead and reject it when both halves are stopwords.
    """
    if len(token) < 6:
        return False
    return _segments_into_stopwords(token, depth=0)


def _segments_into_stopwords(token: str, depth: int) -> bool:
    """Can ``token`` be split end-to-end into stopwords (at least two)?

    Recursive so multi-word tags survive concatenation:
    ``temporarypricecut`` -> temporary + price + cut.
    """
    if depth > 0 and token in _STOPWORDS:
        return True
    if depth >= 3:  # bound the search; real tags are two or three words
        return False
    for cut in range(3, len(token) - 2):
        if token[:cut] in _STOPWORDS and _segments_into_stopwords(token[cut:], depth + 1):
            return True
    return False


def is_brandlike(token: str) -> bool:
    """Is this token plausibly a brand name rather than a pack code?

    Shelf text is full of size and count codes -- ``M58``, ``XL24``, ``92C``,
    ``L54``. They are useful for *matching* two facings of the same SKU, but
    naming a group "92C" would be wrong. A brand candidate must therefore be
    alphabetic (dots and ampersands allowed, so "GOO.N" and "H&S" pass) and at
    least four letters long.
    """
    letters = token.replace(".", "").replace("&", "")
    if not letters.isalpha() or len(letters) < 4:
        return False
    return not _is_stopword_compound(letters)


def dominant_token(records: list[OcrRecord], indices: list[int], min_support: int) -> str | None:
    """Pick a brand-name candidate shared by members of a group.

    A token is only returned when at least ``min_support`` members of the group
    independently read it. One noisy read is never enough to name a brand.
    """
    counter: Counter[str] = Counter()
    read_count = 0
    for i in indices:
        if i < len(records) and records[i].has_text:
            counter.update(set(records[i].tokens))
            read_count += 1
    if not counter or read_count == 0:
        return None

    # Deterministic ordering. Counter.most_common() breaks ties by INSERTION
    # order, and insertion order here follows the order OCR returned its text
    # lines -- which is not stable across runs when crops are read on a thread
    # pool. A two-member group whose crops read "whiskey" and "jennessee" once
    # each would then be named differently on different runs of identical
    # input. Sorting by (-count, token) makes the choice reproducible.
    candidates = sorted(
        ((t, c) for t, c in counter.items() if is_brandlike(t)),
        key=lambda item: (-item[1], item[0]),
    )
    if not candidates:
        return None
    token, support = candidates[0]

    # Corroboration rule: a brand name must be read independently from at least
    # two different crops. OCR misreads stylised pack fonts confidently and
    # often ("RRIES" from a clipped MERRIES, "KAOCDEL" from a Kao logo), but it
    # rarely produces the *same* misreading twice from two different facings.
    # Groups that cannot clear this bar keep their generic "group_00N" name,
    # which is the honest answer.
    if support < max(2, min_support):
        return None
    # The token must also be agreed on by a majority of the crops that were read.
    if support < 0.5 * read_count:
        return None
    return token


_engine: OcrEngine | None = None
_engine_lock = threading.Lock()


def get_ocr_engine(settings: Settings | None = None) -> OcrEngine:
    """Process-wide OCR singleton."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = OcrEngine(settings)
    return _engine


def reset_ocr_engine() -> None:
    """Testing hook."""
    global _engine
    _engine = None
