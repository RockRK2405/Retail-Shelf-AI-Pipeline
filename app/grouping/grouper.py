"""Product grouping: turn detections into brand/product groups.

Pipeline for one image::

    crops -> CNN embedding + colour histogram + (optional) OCR tokens
          -> fused pairwise similarity matrix
          -> agglomerative clustering with a distance threshold
          -> stable group ids, ordered by size

Why a similarity threshold and not k-means: the number of distinct products on
a shelf is unknown and varies per image, so any algorithm that needs ``k`` up
front is the wrong tool. Average-linkage agglomerative clustering with a
distance cutoff discovers the group count from the data.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from app.common.config import Settings, get_settings
from app.common.errors import GroupingError
from app.common.logging import get_logger
from app.common.utils import crop_box
from app.detector.schemas import Detection
from app.grouping.embeddings import CropEmbedder, get_embedder
from app.grouping.ocr import (
    OcrEngine,
    OcrRecord,
    dominant_token,
    get_ocr_engine,
    text_similarity,
)
from app.grouping.schemas import GroupingResult, ProductGroup

logger = get_logger(__name__)

# Shortest OCR token allowed to merge two visual clusters.
_MIN_MERGE_TOKEN_LEN = 4


class ProductGrouper(ABC):
    """Interface every grouping backend implements."""

    @abstractmethod
    def group(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        *,
        threshold: float | None = None,
    ) -> GroupingResult:
        """Assign a group id to every detection."""


class SimilarityGrouper(ProductGrouper):
    """Default grouper: fused visual + textual similarity, then clustering."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: CropEmbedder | None = None,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self.ocr = ocr or get_ocr_engine(self.settings)

    # -- public ------------------------------------------------------------

    def group(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        *,
        threshold: float | None = None,
    ) -> GroupingResult:
        start = time.perf_counter()
        cutoff = self.settings.grouping_threshold if threshold is None else float(threshold)

        if not detections:
            return GroupingResult(threshold=cutoff, grouping_ms=0.0)

        try:
            crops = [crop_box(image, d.bbox.to_dict()) for d in detections]

            # Pass 1 -- visual clustering. Cheap (tens of milliseconds) and it
            # already separates most products.
            cnn, colour = self.embedder.embed_crops(crops)
            visual = self._fuse_visual(cnn, colour)
            cluster_ids = self._cluster(visual, cutoff)

            # Pass 2 -- OCR a few representatives of each visual cluster, then
            # let shared brand text merge clusters that the visual features
            # split (same brand, different pack size or colourway).
            #
            # Reading representatives instead of every crop is what keeps
            # latency bounded: OCR cost scales with the number of *groups*, not
            # with how densely the shelf is stocked.
            ocr_records = self._ocr_representatives(crops, cluster_ids)
            cluster_ids = self._merge_by_text(cluster_ids, ocr_records)

            similarity = self._apply_text_evidence(visual, ocr_records)
            result = self._build_groups(detections, cluster_ids, similarity, ocr_records)
        except GroupingError:
            raise
        except Exception as exc:
            raise GroupingError("Product grouping failed on this image.") from exc

        result.threshold = cutoff
        result.embedding_used = cnn.shape[1] > 0
        result.ocr_used = any(r.has_text for r in ocr_records)
        result.grouping_ms = (time.perf_counter() - start) * 1000.0
        return result

    # -- similarity --------------------------------------------------------

    def _fuse_visual(self, cnn: np.ndarray, colour: np.ndarray) -> np.ndarray:
        """Combine the visual signals into one ``n x n`` similarity matrix."""
        count = colour.shape[0]
        weights: list[float] = []
        matrices: list[np.ndarray] = []

        if cnn.shape[1] > 0 and self.settings.w_embedding > 0:
            # Centred cosine lands in [-1, 1]; rescale to [0, 1].
            matrices.append((cnn @ cnn.T + 1.0) / 2.0)
            weights.append(self.settings.w_embedding)

        if colour.shape[1] > 0 and self.settings.w_color > 0:
            matrices.append(np.clip(colour @ colour.T, 0.0, 1.0))
            weights.append(self.settings.w_color)

        if not matrices:
            raise GroupingError("No usable visual features were produced for grouping.")

        total = float(sum(weights))
        visual = np.zeros((count, count), dtype=np.float32)
        for weight, matrix in zip(weights, matrices):
            visual += (weight / total) * matrix.astype(np.float32)

        visual = np.clip(visual, 0.0, 1.0)
        np.fill_diagonal(visual, 1.0)
        return (visual + visual.T) / 2.0  # enforce exact symmetry

    # -- OCR pass ----------------------------------------------------------

    def _ocr_representatives(
        self, crops: list[np.ndarray], cluster_ids: np.ndarray
    ) -> list[OcrRecord]:
        """Run OCR on a sample of each visual cluster.

        The largest crops of a cluster are chosen because bigger facings carry
        more legible text. Every other crop keeps an empty record.
        """
        records = [OcrRecord() for _ in crops]
        if not self.ocr.available:
            return records

        per_group = max(1, self.settings.ocr_samples_per_group)
        members: dict[int, list[int]] = {}
        for position, cluster in enumerate(cluster_ids):
            members.setdefault(int(cluster), []).append(position)

        chosen: list[int] = []
        for indices in members.values():
            ranked = sorted(indices, key=lambda i: -(crops[i].shape[0] * crops[i].shape[1]))
            chosen.extend(ranked[:per_group])

        budget = max(0, self.settings.ocr_max_crops)
        chosen = sorted(chosen)[:budget]
        if not chosen:
            return records

        read = self.ocr.read_crops([crops[i] for i in chosen])
        for position, record in zip(chosen, read):
            records[position] = record
        return records

    def _merge_by_text(
        self, cluster_ids: np.ndarray, ocr_records: list[OcrRecord]
    ) -> np.ndarray:
        """Merge visual clusters whose representatives read the same brand.

        This is where OCR earns its place: two facings of the same brand in
        different pack sizes often look different enough to land in separate
        visual clusters, and the shared brand text pulls them back together.
        Only tokens that are *unique to one cluster* are used, so a generic
        word appearing across many clusters can never fuse the whole shelf.
        """
        if not any(r.has_text for r in ocr_records):
            return cluster_ids

        tokens_by_cluster: dict[int, set[str]] = {}
        for position, record in enumerate(ocr_records):
            if record.has_text:
                cluster = int(cluster_ids[position])
                tokens_by_cluster.setdefault(cluster, set()).update(record.tokens)

        if len(tokens_by_cluster) < 2:
            return cluster_ids

        # A token is a merge key only if it is strong evidence: at least
        # MIN_TOKEN_LEN characters and not spread across most clusters.
        occurrences: dict[str, list[int]] = {}
        for cluster, tokens in tokens_by_cluster.items():
            for token in tokens:
                if len(token) >= _MIN_MERGE_TOKEN_LEN:
                    occurrences.setdefault(token, []).append(cluster)

        parent = {c: c for c in tokens_by_cluster}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        # A token common to most clusters is a category word, not a brand.
        # "ranch", "italian" and "balsamic" each span a dozen dressing brands;
        # merging on them would fuse the whole aisle into one group.
        #
        # The cost of this guard is the opposite case: on a SINGLE-BRAND aisle
        # the real brand legitimately spans most clusters and is blocked. On a
        # Hong Kong sanitary-pad bay, "kotex" spanned 12 of 20 text-bearing
        # clusters and was refused, leaving Kotex split across four groups by
        # packaging colour. Raise OCR_MERGE_MAX_CLUSTER_SHARE towards 1.0 when
        # you know the image is a single-brand bay.
        limit = max(
            2,
            int(self.settings.ocr_merge_max_cluster_share * len(tokens_by_cluster)),
        )
        for token, clusters in occurrences.items():
            if len(clusters) < 2 or len(clusters) > limit:
                continue
            root = find(clusters[0])
            for other in clusters[1:]:
                parent[find(other)] = root

        merged = cluster_ids.copy()
        for position, cluster in enumerate(cluster_ids):
            key = int(cluster)
            if key in parent:
                merged[position] = find(key)
        return merged

    def _apply_text_evidence(
        self, visual: np.ndarray, ocr_records: list[OcrRecord]
    ) -> np.ndarray:
        """Fold OCR agreement into the reported similarity matrix.

        Used for the ``cohesion`` figure in the response. OCR is *positive
        only*: shared text lifts a pair's score toward 1.0, unreadable text
        never penalises a pair. That asymmetry matters because OCR silently
        fails on glare and angled packs, and a false split costs more here than
        a missed merge.
        """
        w_ocr = self.settings.w_ocr
        if w_ocr <= 0 or not any(r.has_text for r in ocr_records):
            return visual

        count = visual.shape[0]
        text = np.zeros((count, count), dtype=np.float32)
        for i in range(count):
            if not ocr_records[i].tokens:
                continue
            for j in range(i + 1, count):
                if not ocr_records[j].tokens:
                    continue
                score = text_similarity(ocr_records[i].tokens, ocr_records[j].tokens)
                text[i, j] = text[j, i] = score
        np.fill_diagonal(text, 1.0)

        fused = np.clip(visual + w_ocr * text * (1.0 - visual), 0.0, 1.0)
        np.fill_diagonal(fused, 1.0)
        return (fused + fused.T) / 2.0

    # -- clustering --------------------------------------------------------

    def _cluster(self, similarity: np.ndarray, cutoff: float) -> np.ndarray:
        """Agglomerative clustering on ``1 - similarity``."""
        count = similarity.shape[0]
        if count == 1:
            return np.zeros(1, dtype=int)

        distance = np.clip(1.0 - similarity, 0.0, 1.0).astype(np.float64)
        np.fill_diagonal(distance, 0.0)

        try:
            from sklearn.cluster import AgglomerativeClustering

            model = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=max(1e-6, 1.0 - cutoff),
                metric="precomputed",
                linkage="average",
            )
            return model.fit_predict(distance)
        except Exception:
            logger.warning(
                "scikit-learn clustering unavailable; using union-find fallback",
                exc_info=True,
            )
            return _union_find_clusters(similarity, cutoff)

    # -- assembly ----------------------------------------------------------

    def _build_groups(
        self,
        detections: Sequence[Detection],
        cluster_ids: np.ndarray,
        similarity: np.ndarray,
        ocr_records: list[OcrRecord],
    ) -> GroupingResult:
        """Turn raw cluster labels into ordered, stably-named groups."""
        members: dict[int, list[int]] = {}
        for position, cluster in enumerate(cluster_ids):
            members.setdefault(int(cluster), []).append(position)

        # Largest group first; ties broken by first appearance on the shelf so
        # ids are reproducible for the same input.
        ordered = sorted(members.values(), key=lambda idx: (-len(idx), idx[0]))

        groups: list[ProductGroup] = []
        assignments: dict[str, str] = {}

        for number, indices in enumerate(ordered, start=1):
            group_id = f"group_{number:03d}"
            detection_ids = [detections[i].detection_id for i in indices]

            label, source, confidence = self._label_for(indices, ocr_records, group_id)
            groups.append(
                ProductGroup(
                    group_id=group_id,
                    detection_ids=detection_ids,
                    label=label,
                    label_source=source,
                    label_confidence=confidence,
                    cohesion=_mean_intra_similarity(similarity, indices),
                )
            )
            for detection_id in detection_ids:
                assignments[detection_id] = group_id

        _drop_truncated_labels(groups)

        labels = {
            detection_id: group.label
            for group in groups
            for detection_id in group.detection_ids
        }
        return GroupingResult(groups=groups, assignments=assignments, labels=labels)

    def _label_for(
        self, indices: list[int], ocr_records: list[OcrRecord], group_id: str
    ) -> tuple[str, str, float]:
        """Name a group.

        The default name is the synthetic ``group_00N``. A real brand name is
        only used when several members of the group independently read the same
        token -- the system never invents or guesses a brand.
        """
        if len(indices) >= 2:
            token = dominant_token(
                ocr_records, indices, self.settings.ocr_label_min_support
            )
            if token:
                confidences = [
                    ocr_records[i].confidence
                    for i in indices
                    if i < len(ocr_records) and token in ocr_records[i].tokens
                ]
                mean_conf = float(np.mean(confidences)) if confidences else 0.0
                if mean_conf >= self.settings.ocr_label_min_conf:
                    return token.upper(), "ocr", mean_conf
        return group_id, "cluster", 0.0


def _drop_truncated_labels(groups: list[ProductGroup]) -> None:
    """Un-name groups whose label is a clipped reading of a bigger group's.

    A detection box that cuts off the left of a pack yields a *consistent*
    partial read -- "RRIES" from MERRIES on every clipped facing -- so the
    two-independent-readings rule cannot catch it. But a token that is a strict
    substring of another group's label, on the same shelf, is a truncation
    artefact rather than a second brand. The smaller group falls back to its
    ``group_00N`` id; the larger, better-read group keeps the brand name.
    """
    named = [g for g in groups if g.label_source == "ocr"]
    if len(named) < 2:
        return

    # Compare against longer labels first so the fullest reading wins.
    by_length = sorted(named, key=lambda g: -len(g.label))
    for index, group in enumerate(by_length):
        token = group.label.lower()
        for better in by_length[:index]:
            other = better.label.lower()
            if len(token) < len(other) and token in other:
                logger.debug(
                    "dropping truncated label %r in favour of %r",
                    group.label,
                    better.label,
                )
                group.label = group.group_id
                group.label_source = "cluster"
                group.label_confidence = 0.0
                break


def _mean_intra_similarity(similarity: np.ndarray, indices: list[int]) -> float:
    """Average pairwise similarity inside a group (1.0 for singletons)."""
    if len(indices) < 2:
        return 1.0
    sub = similarity[np.ix_(indices, indices)]
    upper = sub[np.triu_indices(len(indices), k=1)]
    return float(np.mean(upper)) if upper.size else 1.0


def _union_find_clusters(similarity: np.ndarray, cutoff: float) -> np.ndarray:
    """Dependency-free single-linkage fallback used if scikit-learn is absent."""
    count = similarity.shape[0]
    parent = list(range(count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(count):
        for j in range(i + 1, count):
            if similarity[i, j] >= cutoff:
                root_i, root_j = find(i), find(j)
                if root_i != root_j:
                    parent[root_j] = root_i

    remap: dict[int, int] = {}
    output = np.zeros(count, dtype=int)
    for i in range(count):
        root = find(i)
        if root not in remap:
            remap[root] = len(remap)
        output[i] = remap[root]
    return output


_grouper: ProductGrouper | None = None


def get_grouper(settings: Settings | None = None) -> ProductGrouper:
    """Process-wide grouper singleton (keeps models resident)."""
    global _grouper
    if _grouper is None:
        _grouper = SimilarityGrouper(settings)
    return _grouper


def reset_grouper() -> None:
    """Testing hook."""
    global _grouper
    _grouper = None
