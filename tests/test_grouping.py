"""Grouping logic: OCR normalisation, label discipline, clustering, schemas."""
from __future__ import annotations

import numpy as np
import pytest

from app.detector.schemas import BBox, Detection
from app.grouping.grouper import _union_find_clusters
from app.grouping.ocr import (
    OcrRecord,
    dominant_token,
    is_brandlike,
    normalise_text,
    text_similarity,
)
from app.grouping.schemas import GroupingResult, ProductGroup


# ------------------------------------------------------- text normalisation
def test_brand_tokens_survive_normalisation():
    assert "goo.n" in normalise_text("GOO.N まっさら")
    assert "merries" in normalise_text("Merries Trusiki")
    assert normalise_text("Head & Shoulders") == ["head", "shoulders"]


def test_packaging_boilerplate_is_stripped():
    tokens = normalise_text("NEW 58 pcs Japan Quality Baby Diapers")
    for noise in ("new", "pcs", "japan", "quality", "baby", "diapers"):
        assert noise not in tokens


def test_normalisation_handles_empty_and_junk_input():
    assert normalise_text("") == []
    assert normalise_text("!!! ??? ...") == []
    assert normalise_text("12 34 56") == []


# -------------------------------------------------------- brand discipline
@pytest.mark.parametrize("token", ["merries", "goo.n", "yokosun", "moony", "bournvita"])
def test_real_brand_names_are_accepted(token):
    assert is_brandlike(token)


@pytest.mark.parametrize("token", ["m58", "xl24", "92c", "l54", "2x", "38"])
def test_pack_size_codes_are_never_used_as_brands(token):
    assert not is_brandlike(token)


def test_a_brand_name_needs_corroboration_from_two_crops():
    """One OCR read is never enough to name a brand."""
    single = [OcrRecord(tokens=["merries"], confidence=0.99), OcrRecord()]
    assert dominant_token(single, [0, 1], min_support=2) is None

    corroborated = [
        OcrRecord(tokens=["merries"], confidence=0.95),
        OcrRecord(tokens=["merries"], confidence=0.93),
    ]
    assert dominant_token(corroborated, [0, 1], min_support=2) == "merries"


def test_a_minority_reading_does_not_name_the_group():
    records = [
        OcrRecord(tokens=["merries"], confidence=0.9),
        OcrRecord(tokens=["goo.n"], confidence=0.9),
        OcrRecord(tokens=["yokosun"], confidence=0.9),
        OcrRecord(tokens=["moony"], confidence=0.9),
    ]
    assert dominant_token(records, [0, 1, 2, 3], min_support=2) is None


def test_groups_without_any_text_stay_unnamed():
    assert dominant_token([OcrRecord(), OcrRecord()], [0, 1], min_support=2) is None


# ------------------------------------------------------- text similarity
def test_shared_brand_text_scores_high():
    assert text_similarity(["merries"], ["merries"]) == pytest.approx(1.0)
    assert text_similarity(["goo.n", "m58"], ["goo.n", "xl38"]) == pytest.approx(0.5)


def test_unreadable_crops_never_penalise_a_pair():
    """OCR is positive-only evidence, so an empty read scores 0, not -1."""
    assert text_similarity([], ["merries"]) == 0.0
    assert text_similarity([], []) == 0.0


def test_disjoint_text_scores_zero():
    assert text_similarity(["merries"], ["goo.n"]) == 0.0


# ------------------------------------------------------------- clustering
def test_identical_items_land_in_one_group():
    similarity = np.ones((4, 4), dtype=np.float32)
    assert len(set(_union_find_clusters(similarity, 0.72).tolist())) == 1


def test_dissimilar_items_land_in_separate_groups():
    similarity = np.eye(4, dtype=np.float32)
    assert len(set(_union_find_clusters(similarity, 0.72).tolist())) == 4


def test_two_blocks_are_discovered_without_being_told_how_many():
    similarity = np.array(
        [
            [1.0, 0.9, 0.1, 0.1],
            [0.9, 1.0, 0.1, 0.1],
            [0.1, 0.1, 1.0, 0.95],
            [0.1, 0.1, 0.95, 1.0],
        ],
        dtype=np.float32,
    )
    labels = _union_find_clusters(similarity, 0.72)
    assert len(set(labels.tolist())) == 2
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_threshold_controls_granularity():
    similarity = np.array(
        [[1.0, 0.8, 0.5], [0.8, 1.0, 0.5], [0.5, 0.5, 1.0]], dtype=np.float32
    )
    assert len(set(_union_find_clusters(similarity, 0.4).tolist())) == 1
    assert len(set(_union_find_clusters(similarity, 0.75).tolist())) == 2
    assert len(set(_union_find_clusters(similarity, 0.95).tolist())) == 3


# ---------------------------------------------------------------- schemas
def test_group_round_trips_and_counts_members():
    group = ProductGroup("group_001", ["det_001", "det_002"], label="MERRIES", label_source="ocr")
    body = group.to_dict()

    assert body["member_count"] == 2
    assert body["group_id"] == "group_001"
    assert body["label"] == "MERRIES"
    assert body["label_source"] == "ocr"


def test_grouping_result_rebuilds_labels_from_json():
    result = GroupingResult(
        groups=[ProductGroup("group_001", ["det_001", "det_002"], label="GOO.N", label_source="ocr")],
        assignments={"det_001": "group_001", "det_002": "group_001"},
    )
    restored = GroupingResult.from_dict(result.to_dict())

    assert restored.labels["det_001"] == "GOO.N"
    assert restored.assignments["det_002"] == "group_001"


def test_unlabelled_group_falls_back_to_its_id():
    assert ProductGroup("group_007", ["det_001"]).to_dict()["label"] == "group_007"


# ------------------------------------------------------------- integration
@pytest.mark.integration
def test_real_grouper_groups_identical_products_together(shelf_image, sample_detections):
    """Two red packs and two blue packs must not all land in one group."""
    from app.common.config import get_settings
    from app.grouping.grouper import get_grouper

    result = get_grouper(get_settings()).group(shelf_image, sample_detections)

    assert 1 < len(result.groups) <= len(sample_detections)
    assert len(result.assignments) == len(sample_detections)

    by_detection = result.assignments
    assert by_detection["det_001"] == by_detection["det_002"], "identical reds should group"
    assert by_detection["det_003"] == by_detection["det_004"], "identical blues should group"
    assert by_detection["det_001"] != by_detection["det_003"], "red and blue must differ"


@pytest.mark.integration
def test_real_grouper_handles_zero_detections(shelf_image):
    from app.common.config import get_settings
    from app.grouping.grouper import get_grouper

    result = get_grouper(get_settings()).group(shelf_image, [])
    assert result.groups == []
    assert result.assignments == {}


@pytest.mark.integration
def test_real_grouper_handles_a_single_detection(shelf_image):
    from app.common.config import get_settings
    from app.grouping.grouper import get_grouper

    detections = [Detection("det_001", BBox(20, 80, 115, 320), 0.9)]
    result = get_grouper(get_settings()).group(shelf_image, detections)

    assert len(result.groups) == 1
    assert result.groups[0].detection_ids == ["det_001"]


# ------------------------------------------------- truncated-label handling
def test_a_clipped_reading_does_not_become_a_second_brand():
    """A box that cuts off a pack yields a consistent partial read.

    "RRIES" from a clipped MERRIES passes the two-readings rule because the
    truncation is systematic, so it is caught by substring suppression instead.
    """
    from app.grouping.grouper import _drop_truncated_labels

    groups = [
        ProductGroup("group_001", ["d1"] * 19, label="MERRIES", label_source="ocr", label_confidence=0.9),
        ProductGroup("group_003", ["d2"] * 4, label="RRIES", label_source="ocr", label_confidence=0.9),
    ]
    _drop_truncated_labels(groups)

    assert groups[0].label == "MERRIES", "the fuller reading must survive"
    assert groups[1].label == "group_003"
    assert groups[1].label_source == "cluster"
    assert groups[1].label_confidence == 0.0


def test_distinct_brands_are_not_suppressed():
    from app.grouping.grouper import _drop_truncated_labels

    groups = [
        ProductGroup("group_001", ["d1"], label="MERRIES", label_source="ocr", label_confidence=0.9),
        ProductGroup("group_002", ["d2"], label="GOO.N", label_source="ocr", label_confidence=0.9),
        ProductGroup("group_003", ["d3"], label="YOKOSUN", label_source="ocr", label_confidence=0.9),
    ]
    _drop_truncated_labels(groups)

    assert [g.label for g in groups] == ["MERRIES", "GOO.N", "YOKOSUN"]


def test_suppression_leaves_unnamed_groups_alone():
    from app.grouping.grouper import _drop_truncated_labels

    groups = [
        ProductGroup("group_001", ["d1"], label="MERRIES", label_source="ocr", label_confidence=0.9),
        ProductGroup("group_002", ["d2"], label="group_002"),
    ]
    _drop_truncated_labels(groups)
    assert groups[1].label == "group_002"


# ------------------------------------------------ promotional-text handling
@pytest.mark.parametrize(
    "shelf_text",
    ["Sale! 4.99", "SAVE 45", "Buy 2 For 9.95", "Special Offer", "GRATIS", "5% OFF MRP"],
)
def test_price_tag_text_never_becomes_a_brand(shelf_text):
    """Shelf-edge price tags land inside product crops.

    On a promotional shelf every crop reads the same word, so "SALE" would
    corroborate itself across twenty facings and be promoted to a brand name --
    observed on a US bacon aisle before these words were added to the stoplist.
    """
    assert normalise_text(shelf_text) == [] or all(
        not is_brandlike(t) for t in normalise_text(shelf_text)
    )


def test_real_brands_survive_the_promotional_stoplist():
    for text, expected in [
        ("GOO.N", "goo.n"),
        ("Merries", "merries"),
        ("PANTENE Rambut Rontok", "pantene"),
        ("Smithfield Thick Cut", "smithfield"),
        ("Dove Hair Boost", "dove"),
        ("KOTEX Soft & Smooth", "kotex"),
    ]:
        assert expected in normalise_text(text), f"{expected!r} lost from {text!r}"


def test_a_shelf_where_every_crop_reads_sale_yields_no_brand():
    """End-to-end of the rule: corroboration must not rescue a stopword."""
    records = [OcrRecord(tokens=normalise_text("Sale! 5.99"), confidence=0.95) for _ in range(6)]
    assert dominant_token(records, list(range(6)), min_support=2) is None


# ------------------------------------------- concatenated shelf-tag text
@pytest.mark.parametrize(
    "compound",
    ["pricecut", "lowprice", "temporarypricecut", "specialoffer",
     "freegift", "buyone", "saveprice", "buyoneget"],
)
def test_concatenated_shelf_tag_text_is_not_a_brand(compound):
    """OCR runs tag phrases together when they are set tight or stacked.

    A US whiskey aisle produced a group labelled "PRICECUT" from the green
    "Price Cut" tags. Listing every concatenation is hopeless, so the token is
    segmented instead and rejected when it is stopwords end to end.
    """
    assert not is_brandlike(compound)
    assert normalise_text(compound) == []


@pytest.mark.parametrize(
    "brand",
    ["kotex", "pantene", "fitvine", "apothic", "tempo", "vinda", "zenses",
     "ponds", "lakme", "bournville", "smithfield", "johnsonville", "playtex"],
)
def test_segmentation_does_not_swallow_real_brands(brand):
    """The segmenter must not decompose a genuine brand into stopwords."""
    assert is_brandlike(brand)
    assert normalise_text(brand) == [brand]


# ------------------------------------------------------------ determinism
def test_label_choice_is_reproducible_under_tied_votes():
    """Ties must not be resolved by insertion order.

    ``Counter.most_common()`` orders equal counts by insertion, and insertion
    order here follows OCR's line order, which is not stable across runs when
    crops are read on a thread pool. A two-member group reading "whiskey" once
    and "jennessee" once was observed getting a different name on different
    runs of byte-identical input.
    """
    forward = [
        OcrRecord(tokens=["whiskey"], confidence=0.9),
        OcrRecord(tokens=["jennessee"], confidence=0.9),
    ]
    reverse = [
        OcrRecord(tokens=["jennessee"], confidence=0.9),
        OcrRecord(tokens=["whiskey"], confidence=0.9),
    ]
    assert dominant_token(forward, [0, 1], min_support=1) == dominant_token(
        reverse, [0, 1], min_support=1
    )


def test_a_clear_majority_still_wins_over_alphabetical_order():
    """The tie-break must not override actual vote counts."""
    records = [
        OcrRecord(tokens=["zenses"], confidence=0.9),
        OcrRecord(tokens=["zenses"], confidence=0.9),
        OcrRecord(tokens=["apothic"], confidence=0.9),
    ]
    assert dominant_token(records, [0, 1, 2], min_support=2) == "zenses"
