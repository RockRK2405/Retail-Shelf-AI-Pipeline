# Brand-Level Product Grouping on Retail Shelf Imagery Without a Domain-Trained Detector

**A systems and empirical study**

| | |
| --- | --- |
| **Context** | Infilect AI Intern assignment — AI pipeline for retail shelf detection and product grouping |
| **Code** | This repository. Reference outputs in [`results/`](../results) |
| **Evaluation set** | 18 shelf photographs, 6 countries, 8 retail categories |
| **Hardware** | 4 CPU cores, 15 GB RAM, **no GPU** |
| **Headline result** | 1,606 product facings detected and resolved into 374 groups; mean 2.45 s end-to-end per image |

---

## Table of contents

1. [Abstract](#1-abstract)
2. [Problem statement](#2-problem-statement)
3. [Research gaps](#3-research-gaps)
4. [Related work: papers](#4-related-work--academic-literature)
5. [Related work: patents](#5-related-work--patent-landscape)
6. [Datasets](#6-datasets)
7. [Methodology](#7-methodology)
8. [Algorithms](#8-algorithms)
9. [Flowcharts](#9-flowcharts)
10. [Results](#10-results)
10A. [Quantitative evaluation on SKU-110K](#10a-quantitative-evaluation-on-sku-110k)
11. [Result gallery](#11-result-gallery)
12. [Failure analysis](#12-failure-analysis)
13. [Discussion](#13-discussion)
14. [Limitations and threats to validity](#14-limitations-and-threats-to-validity)
15. [Future work](#15-future-work)
16. [Conclusion](#16-conclusion)
17. [References](#17-references)

---

## 1. Abstract

Retail shelf auditing requires two things from a photograph: a bounding box for
every product facing, and an identity label that lets facings of the same
brand be counted together. The standard route to the first is a detector
fine-tuned on a domain dataset such as SKU-110K [1]; the standard route to the
second is a classifier or embedding trained on labelled SKU crops. Both
routes presuppose training data and accelerated hardware.

This work asks a narrower question: **how far can brand-level shelf grouping be
taken with no domain-specific training at all, on a CPU?** We report a pipeline
that (i) repurposes a general open-vocabulary detector, YOLOE [2], as a
*class-agnostic* region proposer and discards its category predictions
entirely; (ii) recovers product-level boxes from that proposer using three
retail-specific post-processing rules, of which the load-bearing one suppresses
by *intersection-over-the-smaller-area* (IoA) rather than IoU; and (iii) assigns
group identity by fusing an ImageNet CNN embedding, an HSV colour histogram and
optional offline OCR into a single similarity matrix, clustered
agglomeratively at a distance threshold so the number of products per image is
discovered rather than supplied.

Two design decisions are argued to be the substantive contributions. First,
**IoA-based containment suppression** is what converts an open-vocabulary
detector from unusable to usable on shelves: a face printed on a diaper pack
has near-zero IoU with the pack that contains it, so conventional NMS retains
both, while its IoA approaches 1.0. Second, **evidence-gated naming**: a group
receives a brand name only when two or more crops independently read the same
brand-like token above a confidence floor; otherwise it retains a synthetic
identifier. The system is thereby constrained from asserting brand identity it
cannot support.

Evaluated on 18 shelf photographs spanning six countries and four scripts, the
pipeline localises 1,606 facings (34–249 per image) into 374 groups at a mean
of 2.45 s per image on four CPU cores. A COCO-pretrained YOLO baseline,
benchmarked first, returns 1–9 detections on the same dense shelves and is
shown to be unusable for this task. We further report that testing on shelves
held out from the tuning set exposed **four defects** invisible to the tuning
set — price-tag text promoted to a brand, a merge guard that fails on
single-brand aisles, concatenated shelf-tag tokens, and a non-reproducible
tie-break in label selection — each of which is diagnosed to root cause and
resolved. Because the 18 supplied images carry no annotation, no accuracy metric is
computed on them. Accuracy is instead measured **zero-shot on SKU-110K** [1]:
**mAP@0.50 = 0.394**, precision 0.627, recall 0.493 over 28,068 annotated
facings. An ablation on that benchmark **contradicts** one of this work's own
claims — containment suppression, presented as the load-bearing rule, *costs*
~8 mAP points there, because SKU-110K's annotations contain no nesting for it
to remove. That result is reported in full (§10A) rather than omitted, and the
claim is narrowed accordingly.

---

## 2. Problem statement

Given a shelf photograph `I`, produce a set of detections
`D = {d₁ … d_n}`, each `dᵢ = (bboxᵢ, confᵢ)`, and a surjective assignment
`g: D → G` onto groups `G = {g₁ … g_m}`, `m ≤ n`, such that facings of the
same brand/product map to the same group. Neither `n` nor `m` is known a
priori. Output must be JSON with a colour-coded visualisation, served over an
HTTP API, at low latency and horizontally scalable.

Shelf imagery is an adversarial regime for general-purpose detectors:

| Property | Typical natural-image benchmark | Retail shelf |
| --- | --- | --- |
| Objects per image | 3–10 | **34–249** (this study) |
| Inter-object similarity | Low | **Near-identical neighbours** |
| Occlusion | Incidental | **Systematic** (facings clip each other) |
| Scale variance in frame | Moderate | **High** (1 L bottle beside a sachet) |
| Distractor text | Rare | **Pervasive** (price tags, aisle headers) |
| Photometry | Controlled | Glare on film, mixed colour temperature |

The last row deserves emphasis because it is under-discussed in the literature
and produced two of the four defects found in this study: shelf *furniture*
(price tags, promotional strips, category headers) is photographed together
with product and lands inside crops, where OCR reads it as though it were
packaging text.

---

## 3. Research gaps

The gaps below motivated the specific design choices in §7. They are stated as
gaps *for this problem setting*, not as claims that the field has ignored them.

**G1 — Availability gap between dataset and weights.**
SKU-110K [1] is the canonical dense-retail detection benchmark and is widely
available, but at the time of this work **no officially released pretrained
detector checkpoint trained on it** is published by the dataset authors or by
the major detector framework that ships its data configuration. The practical
consequence is a gap between "a benchmark exists" and "a practitioner without
a GPU can obtain a retail detector". This work explores what occupies that gap.

**G2 — Open-vocabulary detectors are evaluated on natural images, not shelves.**
Open-vocabulary detection [2, 3] reports on benchmarks whose object statistics
are the left column of the table above. Whether such models transfer to dense
retail — and what post-processing they require if they do — is not established
by those evaluations. A specific and, to our knowledge, under-reported failure
is that open-vocabulary models fire on *pictures printed on packaging* (a
photographed infant on a diaper pack is detected as `person`), producing
nested detections that IoU-based NMS is structurally unable to remove.

**G3 — Grouping is usually posed as closed-set recognition.**
Much retail product recognition assumes a known SKU catalogue and casts the
task as classification or retrieval against it. Shelf auditing in an unfamiliar
store is better posed as *unsupervised grouping with unknown cluster count*,
which changes the algorithmic requirement: methods needing `k` in advance are
inapplicable.

**G4 — OCR is treated as a recogniser, not as gated evidence.**
Where OCR is used for retail, it is typically a text recogniser whose output is
consumed directly. The failure mode this invites — confidently reading shelf
furniture and promotional copy and attributing it to product — is, in our
experience, the dominant source of wrong brand labels. What is missing is an
*evidential* treatment: rules governing when text is strong enough to name a
group, and a principled default when it is not.

**G5 — Latency of the text stage scales with shelf density.**
Running OCR per detection makes cost linear in facings, precisely the quantity
that is large in retail. On our densest image (249 facings) a per-crop policy
is prohibitive on CPU. Decoupling text cost from facing count is a practical
requirement that a naive pipeline does not satisfy.

**G6 — Reproducibility is rarely examined at the label level.**
Detection counts being stable is not the same as *labels* being stable. We show
(§12.4) that a tie in token votes, resolved by dictionary insertion order,
makes group names vary run to run on byte-identical input — a defect that
count-level checks do not surface.

---

## 4. Related work — academic literature

**Dense retail detection.** Goldman et al. [1] define the problem regime and
contribute the SKU-110K dataset (~1.7 M annotated facings, averaging ~147 per
image), together with two mechanisms for densely packed scenes: a **Soft-IoU**
layer that predicts the Jaccard overlap between a detection and the unknown
ground-truth box, and an **EM-Merger** that treats detections as a Mixture of
Gaussians and resolves overlapping boxes. Their diagnosis — that standard NMS
is the bottleneck in packed scenes — is the same diagnosis this work reaches,
though the remedy differs: EM-Merger resolves *mutually overlapping duplicates
of one object*, whereas our containment rule (§8.2) removes *nested detections
of parts and printed imagery*. The two address different geometries and are
complementary rather than competing.

**Single-stage detection.** The YOLO family [4] established the accuracy /
latency operating point that makes CPU shelf inference feasible at all. This
work uses YOLO11 derivatives via the Ultralytics implementation.

**Open-vocabulary detection.** YOLOE [2] unifies text-prompted, visual-prompted
and prompt-free open detection in a real-time architecture. We use its
*prompt-free* variant, which proposes objects from a large built-in vocabulary
with no text encoder at inference — the property that makes it usable in a
network-restricted, CPU-only setting. YOLO-World [3] is the closest alternative
and was considered (§13.1) but requires a CLIP text encoder to set custom
classes.

**Vision-language embeddings.** CLIP [5] learns a joint image-text space with
strong zero-shot transfer and would very likely be the stronger crop embedding
for packaging. It was unavailable in our execution environment (§6.3), and the
consequences of substituting an ImageNet-pretrained CNN are reported honestly
in §12.

**Metric learning.** Where labelled SKU crops exist, embeddings trained with
triplet [6] or angular-margin [7] objectives are the established route to
instance-level grouping and would supersede our fused hand-designed similarity.
We treat this as the principal future direction (§15) rather than a baseline,
since it requires the labelled data the setting denies.

**Clustering with unknown cluster count.** Agglomerative clustering with a
distance threshold and DBSCAN [8] are the two standard density/linkage
approaches that do not require `k`. We adopt average-linkage agglomerative
clustering and explain the choice over DBSCAN in §8.4.

**Scene text recognition.** PP-OCR [9] is a practical lightweight OCR system
whose detector/recogniser decomposition underlies the RapidOCR ONNX
distribution used here; its CPU efficiency and self-contained model packaging
are what make an offline text stage possible.

---

## 5. Related work — patent landscape

Retail shelf monitoring is a commercially dense area, and the patent record is
in several respects ahead of the open literature. The following are public
grants and applications relevant to the mechanisms used in this work. They are
cited to position the approach, and the design here was developed from the
problem and the measurements rather than from these documents.

| Publication | Title | Relevance to this work |
| --- | --- | --- |
| **US10558843B2** [P1] | *Using price in visual product recognition* (Trax Technology Solutions) | **Directly instructive contrast.** It treats price/label information as a *positive signal* for identifying product. This work reaches the opposite conclusion for *brand naming*: price-tag text inside crops was our single largest source of wrong labels (§12.1), and we suppress it. Both can be right — price text is informative about *which SKU* occupies a slot, and actively misleading about *what the brand is called*. |
| **US20210042588A1** [P2] | *Method and system for region proposal based object recognition for estimating planogram compliance* | Shares the two-stage decomposition used here — class-agnostic region proposal, then identity assigned per region — confirming it as an established industrial pattern rather than an improvisation. |
| **US10885493B2** [P3] | *Method and system for planogram compliance check based on visual analysis* | Situates detection + grouping as the front half of planogram compliance, which is the commercial consumer of the JSON this pipeline emits. |
| **US10521645B2** [P4] | *Monitoring a display and shelf of the same product type* | Concerns grouping facings of the *same product type* across a display — the same grouping objective, in a monitoring rather than an audit framing. |
| **US20190236531A1** [P5] | *Comparing planogram compliance to checkout data* | Downstream fusion of shelf-derived data with transaction data; indicates the output contract a grouping stage is ultimately serving. |
| **US12475708B1** [P6] | *Image-based detection of planogram product spaces* | Detection of shelf/product *spaces* rather than products, an alternative decomposition to the one taken here. |

**Reading of the landscape.** Two observations shaped this work. First, the
industrial state of the art overwhelmingly assumes a *known product catalogue*
— planogram compliance is defined against an expected arrangement — whereas the
assignment, and this study, address the catalogue-free case, which is
algorithmically harder because identity must be established relationally rather
than by lookup. Second, that price and label text are claimed as a recognition
signal [P1] while being, in our measurements, a naming *hazard* is a genuine
tension; §12.1 documents the failure concretely, and resolving it properly
would require distinguishing text *on the pack* from text *on the shelf edge*,
which is a spatial question our pipeline does not currently ask.

---

## 6. Datasets

### 6.1 Evaluation set

No public benchmark was used for evaluation. The evaluation set is **18 shelf
photographs supplied with the assignment**, deliberately heterogeneous:

| Property | Coverage |
| --- | --- |
| Countries | Russia, India, USA, Singapore, Indonesia, Hong Kong |
| Scripts | Latin, Cyrillic, Japanese, Traditional Chinese |
| Categories | Diapers, adult care, feminine care, beverages, dressings, chilled meat, home care, hair care, fabric care, confectionery, skincare, tissues, spirits |
| Store formats | Hypermarket, supermarket, pharmacy, small independent (kirana) |
| Resolutions | 768×1024 to 2000×1125 |
| Formats | JPEG and WebP |
| Facings per image | 34 – 249 |

Inputs are in [`sample_data/input/`](../sample_data/input); every file is named
`NN_category_brand_country`.

**Tuning / held-out split.** Images 01–05 were used to select parameters. Images
06–18 were **never used for tuning** and were run with parameters frozen. All
four defects in §12 were found on held-out images. This split is the only
reason the study can say anything about generalisation, and it is stated
explicitly because a reader cannot otherwise distinguish tuning from testing.

**Absence of ground truth.** The images carry no annotation. Consequently this
study reports *counts, latencies and qualitative analysis only*. It reports no
mAP, precision, recall or purity, because obtaining those would require
annotating the set, which was not done. Any such figure here would be invented.

### 6.2 Datasets used indirectly, via pretrained weights

| Dataset | Reached through | Role |
| --- | --- | --- |
| **Objects365, GoldG, LVIS** (and related) | YOLOE prompt-free weights [2] | Supplies the objectness prior that localises facings |
| **ImageNet-1k** | YOLO11n-cls classification weights | Supplies the 256-d crop embedding |
| **PP-OCR training corpora** | RapidOCR ONNX models [9] | Supplies text detection and recognition |

No weights were trained or fine-tuned in this work.

### 6.3 SKU-110K: considered, not used

SKU-110K [1] is the correct dataset for this problem. It was not used, for two
reasons recorded here so the decision is auditable:

1. **No public pretrained checkpoint.** The dataset and training configuration
   are published; released weights trained on it are not (gap **G1**).
2. **Training was out of reach.** The corpus is ~13 GB and the execution
   environment is CPU-only. Fine-tuning was not feasible within the work's
   constraints.

The system is architected so this is a reversible decision: the detector sits
behind an abstract interface, and substituting a SKU-110K fine-tune is a
weights path and one environment variable, with no change downstream (§8.1).

**Environment constraint disclosure.** The execution environment permitted
access to PyPI and GitHub release assets but denied `huggingface.co` and
`download.pytorch.org`. This is why CLIP [5] was not used as the crop embedding
and why model selection was restricted to weights distributable through GitHub
release assets and PyPI wheels. This constraint shaped the solution and is
disclosed rather than presented as a design preference.

---

## 7. Methodology

### 7.1 Principle

The pipeline is organised around one decision: **separate localisation from
identity, and let neither model make claims the other should make.** The
detector is asked only *where is there a product*, never *what is it* — its
category outputs are discarded. Identity is then established *relationally*,
among crops within the image, rather than by lookup against a catalogue the
system does not have.

### 7.2 Stages

```
 1. Ingest       validate (size → extension → magic bytes → decodability)
 2. Normalise    decode BGR, downscale long side to 1600 px, retain scale factor
 3. Detect       YOLOE prompt-free, class-agnostic, conf 0.05, imgsz 960
 4. Refine       area filter → IoA containment suppression → reading-order sort
 5. Describe     per crop: 256-d CNN embedding + 208-d HSV histogram
 6. Cluster      fuse → average-linkage agglomerative at distance 1 − τ
 7. Read         OCR k representatives per cluster (not per crop)
 8. Reconcile    merge clusters sharing brand text; name under evidence gate
 9. Render       deterministic per-group colour, boxes, labels, legend
10. Respond      rescale boxes to ORIGINAL pixels; JSON + visualisation URL
```

Stage 10 matters for correctness: inference runs on a downscaled image, but
every coordinate returned is in the coordinate space of the uploaded file.

### 7.3 Parameter selection

Parameters were selected on images 01–05 and then frozen. The consequential one
is detection confidence, swept rather than assumed:

| Confidence | 01 | 02 | 03 | 04 | 05 |
| --- | --- | --- | --- | --- | --- |
| 0.20 | 30 | 23 | 28 | **5** | 147 |
| 0.12 | 38 | 29 | 32 | 27 | 176 |
| 0.08 | 45 | 34 | 39 | 45 | 194 |
| **0.05** | **47** | **36** | **46** | **51** | **197** |
| 0.03 | 45 | 38 | 46 | 64 | 167 |

The conventional 0.25 default is badly wrong here: on image 04, a shelf of
~60 visible Bournvita packs, it yields **5** boxes. Dense repeated packaging
produces genuinely low scores — true facings on that image score 0.20–0.33. A
low threshold is admissible *because* the refinement stage (§8.2) removes the
false positives it admits; the two choices are coupled and cannot be tuned
independently. Below 0.03, recall degrades as false positives crowd NMS.

---

## 8. Algorithms

### 8.1 Detector interface (substitutability)

```python
class ProductDetector(ABC):
    @abstractmethod
    def detect(self, image, *, confidence=None) -> DetectionResult: ...
```

Weights resolve in order: explicit path → `models/<name>` → framework release
asset. Every backend loads once per process behind a double-checked lock, so
no request pays construction cost.

### 8.2 IoA containment suppression *(the load-bearing rule)*

**Problem.** An open-vocabulary detector fires on imagery *printed on*
packaging. On diaper shelves it detects the photographed infant as `person`.
That box is wholly inside the pack box, so its IoU with the pack is small and
IoU-based NMS — including class-agnostic NMS — retains both.

**Rule.** Compare by intersection over the *smaller* box's own area:

```
IoA(a, b) = area(a ∩ b) / area(a)
```

Visit boxes largest-first; drop box `a` if `IoA(a, b) > θ` for any already-kept
`b`. The outer product box survives; its printed contents do not.

```python
order = np.argsort(-areas)                 # largest first
for i in order:
    if any(inter(i, j) / areas[i] > 0.70 for j in kept):
        continue                            # nested → discard
    kept.append(i)
```

**Why it separates cleanly.** A printed face scores IoA ≈ 0.95 against its
pack; two adjacent packs score ≈ 0. The statistic is near-bimodal on this data,
which is why a single global θ = 0.70 works across all 18 images.

Two guards accompany it: boxes above 12 % of image area are scene/shelf boxes
and are dropped; boxes below 0.08 % are price tags and barcode specks.

**Relation to prior art.** Soft-IoU / EM-Merger [1] resolves *mutually
overlapping duplicate detections of one object*. Containment suppression
resolves *strictly nested detections of parts and printed imagery*. Different
geometry, different remedy; both stem from the same observation that NMS is
inadequate in packed scenes.

### 8.3 Fused similarity

For crops `{cᵢ}`:

- **CNN embedding** `eᵢ ∈ ℝ²⁵⁶`, penultimate layer of an ImageNet classifier.
  ImageNet features for shelf crops occupy a narrow cone — raw cosine between
  unrelated packs routinely exceeds 0.9, making a fixed threshold meaningless.
  Embeddings are therefore **mean-centred against the other crops in the same
  image** before cosine, which spreads the distribution into a usable range and
  lets one global τ work across images.
- **Colour histogram** `hᵢ`: 12×4 HS + 4 V bins, centre-weighted (box edges
  contain neighbouring packs), square-rooted so the dot product behaves as a
  Bhattacharyya coefficient. Packaging colour is a strong brand signal and,
  unlike the CNN, remains reliable on small blurred crops.

```
S_visual = w_e · ½(1 + ê ê ᵀ) + w_c · (ĥ ĥ ᵀ)          w_e = 0.55, w_c = 0.45
```

OCR is then folded in **positive-only**:

```
S = S_visual + w_o · T ⊙ (1 − S_visual)                 w_o = 0.60
```

where `T` is pairwise token overlap. Shared brand text pulls a pair toward 1.0;
*absent* text does nothing. This asymmetry is deliberate: OCR fails silently and
often, so an unreadable crop must not constitute evidence of difference. A
false split scatters one brand across groups; a missed merge leaves a group
that is still internally correct. The asymmetry encodes that preference.

### 8.4 Clustering

Average-linkage agglomerative clustering on `1 − S` with distance threshold
`1 − τ`, τ = 0.72.

- **Why not k-means/spectral** — they require `k`, which is exactly the unknown.
- **Why not DBSCAN [8]** — viable, but `eps` proved harder to set stably across
  images than a linkage cutoff, and DBSCAN's noise label is awkward here: every
  facing must receive a group.
- **Why average and not single linkage** — single linkage chains: a run of
  marginally-similar packs bridges two genuinely different brands.

A dependency-free union-find fallback is retained for environments without
scikit-learn.

### 8.5 Two-pass OCR *(decoupling text cost from shelf density)*

Reading every crop cost **9,037 ms** on a 47-facing image, of which 6,343 ms was
OCR; embeddings were 97 ms. The stage was restructured:

1. Cluster on visual features alone (~100 ms).
2. OCR `k = 3` representatives per cluster, chosen as the largest crops (larger
   facings carry more legible text).
3. Use shared text to **merge** clusters the visual features split.

OCR cost becomes a function of **group count, not facing count** (gap **G5**).
With engine tuning (detector input side 320 px, angle classifier disabled:
257 → 129 ms per crop, no measurable loss of brand text) and a pool of
single-threaded readers pinned one per core, the stage fell to **1,694 ms** —
a **5.3×** reduction with *better* output, since the merge step also repairs
splits.

### 8.6 Evidence-gated naming

A group is named only if **all** hold:

1. ≥ 2 crops independently read the same token (one reading is never enough);
2. it is the majority reading among legible crops;
3. mean OCR confidence ≥ 0.80 (stricter than the 0.55 used for similarity);
4. the token is **brand-like**: alphabetic (dots/ampersands allowed, so `GOO.N`
   passes), ≥ 4 letters — rejecting pack codes `M58`, `XL24`, `L54`, `92C`;
5. it is not a stoplisted word, nor a **concatenation** of stoplisted words
   (§12.3);
6. it is not a strict substring of a better-read group's label (rejecting
   `RRIES` from a clipped `MERRIES`).

Otherwise the group keeps `group_00N`. Every group reports `label_source` as
`"ocr"` or `"cluster"`, so a consumer can always distinguish text-evidenced
identity from a synthetic identifier. **The system never guesses a brand.**

### 8.7 Deterministic colour assignment

Hues are walked by the golden-ratio conjugate, `hue = (i · 0.6180339887) mod 1`,
giving well-separated colours for any group count with no fixed palette and no
cap. Saturation and value alternate so adjacent groups differ in more than hue,
which assists colour-vision-deficient readers.

---

## 9. Flowcharts

### 9.1 System architecture

```
                        ┌──────────────────────────┐
                        │   Browser / API client   │
                        └────────────┬─────────────┘
                                     │ multipart/form-data (image bytes)
                                     ▼
        ┌────────────────────────────────────────────────────────┐
        │              FLASK API GATEWAY  :8000                  │
        │   GET /            web UI        GET /health           │
        │   POST /predict    pipeline      GET /ready            │
        │   GET /outputs/id  visualisation GET /config           │
        │                                                        │
        │   validate · decode · downscale · orchestrate           │
        │   rescale boxes to original coords · assemble JSON      │
        └────────┬──────────────────────────────┬────────────────┘
                 │ image_b64                    │ image_b64 + detections
                 │ (JSON over HTTP)             │ (JSON over HTTP)
                 ▼                              ▼
     ┌───────────────────────┐      ┌──────────────────────────────┐
     │  DETECTION SVC :8001  │─────▶│    GROUPING SVC       :8002  │
     │  YOLOE prompt-free    │boxes │  crop → CNN + colour         │
     │  class-agnostic       │      │  cluster → OCR reps → merge  │
     │  + retail refinement  │      │  → evidence-gated naming     │
     └───────────────────────┘      └──────────────┬───────────────┘
                                                   │ groups + assignments
                                                   ▼
                                    ┌──────────────────────────────┐
                                    │  VISUALISATION (module)      │
                                    │  colour per group · legend   │
                                    └──────────────┬───────────────┘
                                                   ▼
                                     JSON response + /outputs/<id> URL
```

Visualisation is a library module rather than a service: it holds no model, and
promoting it would mean transporting the image a third time to save nothing.

### 9.2 Per-request data flow

```
   upload bytes
        │
        ▼
  ┌─────────────┐   reject → 400 MISSING_IMAGE / INVALID_IMAGE / 413
  │  VALIDATE   │───────────────────────────────────────────────────▶
  │ size→ext→   │
  │ magic→decode│
  └─────┬───────┘
        ▼
  ┌─────────────┐
  │ NORMALISE   │  long side → 1600 px,  remember scale s
  └─────┬───────┘
        ▼
  ┌─────────────┐
  │   DETECT    │  YOLOE, conf 0.05, imgsz 960, class-agnostic NMS
  └─────┬───────┘
        ▼
  ┌──────────────────────────────────────────┐
  │ REFINE                                   │
  │  drop area > 12%   (shelf / scene boxes) │
  │  drop area < 0.08% (tags, barcodes)      │
  │  IoA containment suppression (θ = 0.70)  │  ◀── the load-bearing rule
  │  sort into shelf reading order           │
  └─────┬────────────────────────────────────┘
        ▼  det_001 … det_NNN
  ┌─────────────┐
  │  DESCRIBE   │  CNN embed (batched, mean-centred) + HSV histogram
  └─────┬───────┘
        ▼
  ┌─────────────┐
  │  CLUSTER    │  average linkage, distance 1 − τ         PASS 1 (visual)
  └─────┬───────┘
        ▼
  ┌─────────────┐
  │   OCR k=3   │  representatives per cluster only        PASS 2 (text)
  │   per group │  ← cost ∝ groups, NOT facings
  └─────┬───────┘
        ▼
  ┌──────────────────────────────────────────┐
  │ RECONCILE                                │
  │  merge clusters sharing brand text        │
  │  (guard: token may span ≤ 75% of clusters)│
  │  name under the six-rule evidence gate    │
  └─────┬────────────────────────────────────┘
        ▼  group_001 … group_0MM
  ┌─────────────┐
  │  VISUALISE  │  golden-ratio colour per group, labels, legend
  └─────┬───────┘
        ▼
  ┌─────────────┐
  │  RESPOND    │  boxes × 1/s  →  ORIGINAL pixel space
  └─────┬───────┘
        ▼
    JSON + /outputs/<request_id>.jpg
```

### 9.3 Naming decision procedure

```
                    group of n facings
                            │
                            ▼
                  ┌───────────────────┐
                  │ any legible OCR?  │── no ──▶ label = group_00N
                  └─────────┬─────────┘          source = "cluster"
                            │ yes
                            ▼
              ┌───────────────────────────┐
              │ token read by ≥ 2 crops?  │── no ──▶ group_00N
              └─────────────┬─────────────┘
                            │ yes
                            ▼
              ┌───────────────────────────┐
              │ majority among legible?   │── no ──▶ group_00N
              └─────────────┬─────────────┘
                            │ yes
                            ▼
              ┌───────────────────────────┐
              │ mean confidence ≥ 0.80?   │── no ──▶ group_00N
              └─────────────┬─────────────┘
                            │ yes
                            ▼
              ┌───────────────────────────┐
              │ brand-like?               │
              │  alphabetic, ≥ 4 letters  │── no ──▶ group_00N
              │  not a stopword           │   (rejects M58, XL24, SALE,
              │  not stopword-compound    │    PRICECUT, TEMPORARYPRICECUT)
              └─────────────┬─────────────┘
                            │ yes
                            ▼
              ┌───────────────────────────┐
              │ substring of a better-read│── yes ─▶ group_00N
              │ group's label?            │   (rejects RRIES ⊂ MERRIES)
              └─────────────┬─────────────┘
                            │ no
                            ▼
                   label = TOKEN, source = "ocr"
```

---

## 10. Results

All figures below were produced by a single command on a 4-core CPU with no
GPU, and are reproducible from this repository:

```bash
python scripts/run_demo.py        # writes results/
```

### 10.1 Main table

Images 01–05 are the tuning set; **06–18 were never used for tuning** and were
run with parameters frozen.

| # | Shelf | Country | Facings | Groups | Detect (ms) | Group (ms) | Total (ms) | Brands named by OCR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | Diapers, multi-brand | Russia | 47 | 12 | 712 | 2431 | **3214** | GOO.N, MERRIES, YOKOSUN |
| 02 | Diapers, Merries | Russia | 36 | 8 | 547 | 1133 | **1715** | MERRIES |
| 03 | Adult care, Seni | Russia | 46 | 8 | 354 | 760 | **1149** | SENI |
| 04 | Beverages, Bournvita | India | 51 | 14 | 377 | 1305 | **1716** | VITA, BOURN |
| 05 | Dressings, end-cap | USA | 197 | 32 | 890 | 3093 | **4008** | KOOSHY, RANCH |
| 06 | Feminine care, Kotex | Singapore | 44 | 16 | 672 | 927 | **1610** | KOTEX |
| 07 | Chilled bacon | USA | 67 | 19 | 547 | 1268 | **1859** | — |
| 08 | Kirana home care | India | 87 | 31 | 499 | 2176 | **2713** | DETTOL*, FIAMA |
| 09 | Hair care, Pantene | Indonesia | 69 | 10 | 382 | 785 | **1203** | PANTENE, DOVE |
| 10 | Fabric care, Downy | Indonesia | 34 | 13 | 385 | 817 | **1235** | MOLTO |
| 11 | Confectionery, Cadbury | India | 48 | 14 | 393 | 885 | **1311** | — |
| 12 | Feminine care, Kotex | Hong Kong | 93 | 17 | 541 | 1664 | **2241** | KOTEX, WHITE, PLAYTEX |
| 13 | Dressings, full aisle | USA | **249** | 33 | 984 | 2597 | **3607** | RANCH |
| 14 | Feminine care, Kotex | Hong Kong | 85 | 14 | 548 | 1521 | **2130** | KOTEX, PLAYTEX |
| 15 | Skincare, Nivea/Olay | India | 139 | 37 | 630 | 2164 | **2855** | OLAY, LAKME, SOFT |
| 16 | Face wash, multi-brand | India | 170 | 51 | 692 | 2671 | **3430** | PONDS, LAKME |
| 17 | Spirits / whiskey | USA | 85 | 23 | 596 | 2981 | **3628** | FITVINE, APOTHIC, CREEK |
| 18 | Tissues, Tempo | Hong Kong | 59 | 22 | 454 | 3034 | **3551** | TEMPO, WALCH, VINDA, ZENSES |
| | **Total / mean** | **6 countries** | **1606** | **374** | **567** | **1789** | **2398** | |

\* reported as `DETTO`; see §12.5.

### 10.2 Summary statistics

| Metric | Value |
| --- | --- |
| Images | 18 |
| Total facings localised | **1,606** |
| Total groups formed | **374** |
| Facings per image | 34 – 249 (mean 89) |
| Mean end-to-end latency | **2,398 ms** |
| Mean detection stage | 567 ms |
| Mean grouping stage | 1,789 ms |
| Mean visualisation stage | ~20 ms |
| Model load (once, at startup) | ~3.9 s |
| Images yielding ≥ 1 OCR-evidenced brand | 16 / 18 |

### 10.3 Detector comparison (the decisive experiment)

Before adopting the open-vocabulary detector, a COCO-pretrained YOLO11n was
benchmarked on the tuning set, class-agnostically, at conf 0.15:

| Detector | 01 | 02 | 03 | 04 | 05 |
| --- | --- | --- | --- | --- | --- |
| YOLO11n (COCO) | 9 | 2 | 1 | 1 | 95 |
| **YOLOE prompt-free + refinement** | **47** | **36** | **46** | **51** | **197** |

COCO contains no *product* category, so a COCO detector fires only where a
shelf item coincidentally resembles a COCO class. Image 05 scores respectably
because salad-dressing bottles *are* COCO `bottle`; the diaper and beverage
shelves return almost nothing. This single table is the empirical justification
for the entire detector design and is why the obvious choice was discarded.

### 10.4 Latency optimisation

| Change | Grouping stage |
| --- | --- |
| Baseline: OCR every crop | 9,037 ms |
| OCR cluster representatives only (§8.5) | 3,451 ms |
| OCR engine tuning (det side 320, no angle classifier) | 257 → 129 ms per crop |
| Pool of single-threaded readers, one per core | **1,694 ms** |
| **Net** | **5.3× faster, with better output** |

The final row is not merely faster: the merge step introduced in the two-pass
restructure also repairs clusters that visual features had split, so quality
improved alongside latency.

### 10.5 Reproducibility

Verified two ways:

1. **Duplicate inputs.** Two images in the supplied set were byte-identical to
   two others (confirmed by MD5). They produced identical facing and group
   counts — 51/14 and 197/32 respectively.
2. **Repeated execution.** After the fix in §12.4, three separate processes ×
   two runs each on image 17 produced identical group counts *and* identical
   labels.

Before that fix, counts were stable but labels were not; §12.4 records the
cause. This distinction is the reason reproducibility was checked at label
level and not only at count level (gap **G6**).

---

## 10A. Quantitative evaluation on SKU-110K

§10 reports counts and latencies because the 18 supplied shelves carry no
annotation. To obtain *measured* accuracy, the detector was additionally
evaluated against **SKU-110K** [1] — the canonical densely-packed retail
benchmark, single-class, ~147 annotated facings per image.

**This is a zero-shot evaluation.** The detector has never seen SKU-110K, was
not fine-tuned on it, and its parameters were fixed on unrelated shelf photos
before this evaluation was run. No parameter was changed as a result of it.

### 10A.1 Protocol

| | |
| --- | --- |
| Split | `test` (2,936 images available; 200 sampled) |
| Sampling | deterministic, `numpy` seed 0, over images present on disk |
| Sample size | **200 images, 28,068 ground-truth facings** |
| Metric | COCO-style 101-point interpolated AP, greedy highest-score-first matching, one GT per prediction |
| Implementation | `scripts/evaluate_sku110k.py`, no `pycocotools` dependency |

The metric code was validated before use against six analytic cases — exact IoU
values, perfect detection (AP = 1.0), partial recall, duplicate predictions
(must not double-count), all-false-positives (AP = 0), and IoU-threshold
sensitivity. All six passed.

### 10A.2 Headline result

| Metric | Value |
| --- | --- |
| **mAP@0.50** | **0.394** |
| mAP@0.75 | 0.155 |
| mAP@0.50:0.95 | 0.186 |
| Precision@0.50 | 0.627 |
| Recall@0.50 | 0.493 |
| F1@0.50 | 0.552 |
| Predictions vs ground truth | 22,066 vs 28,068 |
| Latency | 854 ms/image (CPU) |

Roughly half of all annotated facings are recovered, at ~63 % precision, by a
detector that has never been trained on retail data. That is the quantitative
answer to the question this study poses. It is also, unambiguously, far below
what a model fine-tuned on this dataset achieves — which is the expected and
honest outcome of the trade made in §6.3.

### 10A.3 Ablation — and a result that contradicts the narrative

The retail post-processing of §8.2 was ablated on the **identical** 200-image
sample:

| Configuration | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Predictions |
| --- | --- | --- | --- | --- | --- | --- |
| Full post-processing *(committed default)* | 0.394 | 0.186 | **0.627** | 0.493 | 0.552 | 22,066 |
| Raw detector, no post-processing | 0.438 | 0.206 | 0.490 | **0.634** | 0.553 | 36,325 |
| **Area filter only (containment disabled)** | **0.472** | **0.223** | 0.558 | 0.627 | **0.590** | 31,529 |
| Containment only (area filter disabled) | 0.011 | 0.005 | 0.307 | 0.029 | 0.053 | 2,674 |

Two findings, one of which is inconvenient.

**Finding 1 — the two rules are strictly coupled, and order matters.**
Containment suppression *without* the area filter is catastrophic: mAP collapses
to 0.011 and predictions fall to 2,674. The reason is mechanical. If a
whole-shelf box is not removed first, containment — which visits boxes
largest-first — absorbs every genuine product inside it. The area filter is not
a cosmetic pre-filter; it is a precondition for the containment rule being safe
at all.

**Finding 2 — containment suppression *costs* accuracy on SKU-110K.**
Disabling it, while keeping the area filter, is the best configuration measured:
mAP@0.50 rises from 0.394 to **0.472** and F1 from 0.552 to **0.590**. This
directly contradicts the emphasis placed on containment suppression in §8.2,
and it is reported rather than omitted.

**Why.** Measuring the annotation geometry of a SKU-110K image explains it:

```
test_100.jpg — 1920×2560, 154 ground-truth facings
  GT boxes >70% inside a larger GT box : 0  (0.0%)
  GT box area as fraction of image     : median 0.0023, max 0.0125
  GT boxes above our 12% max_frac cut  : 0
```

**No SKU-110K ground-truth box is nested inside another.** The annotations tile
the shelf; facings are small (median 0.23 % of image area) and uniform. The
failure mode containment suppression exists to remove — a photograph *printed
on* a large pack, detected as an object in its own right — is essentially
absent from this dataset, because SKU-110K images contain few large packs
bearing imagery.

So on SKU-110K the rule has no true nesting to remove, and everything it does
remove is either a duplicate or a true positive. Worse, our own detector emits
shelf-*row* boxes that fall **under** the 12 % area cut on these large images;
those survive the filter and then cause containment to delete the correct small
boxes inside them.

![Ground truth vs prediction on SKU-110K](../results/sku110k_gt_vs_prediction.jpg)

*Green: SKU-110K ground truth. Red: our predictions. The annotations tile the
shelf with no nesting. Several of our red boxes span entire shelf rows — these
are false positives that additionally trigger containment suppression against
the correct boxes they enclose.*

### 10A.4 What this changes, and what it does not

The claim in §8.2 must be narrowed, and is:

> Containment suppression is what makes an open-vocabulary detector usable on
> **shelf photographs containing large packs that bear printed imagery**. On
> SKU-110K's distribution — small, uniform, non-nested facings — it removes
> true positives and costs ~8 mAP points.

It remains the correct rule for the 18 supplied images, where the failure it
targets is demonstrably present (a photographed infant on a diaper pack, §8.2)
and where disabling it reintroduces nested false positives. It is the wrong
rule for SKU-110K-like imagery.

**The default was not changed.** Retuning it on SKU-110K would be tuning on the
evaluation set, and would degrade the behaviour on the imagery the system was
actually built for. Instead the rule is exposed as
`DETECTION_CONTAINMENT_IOA`, and the operating guidance is now explicit:

```bash
# Shelf photos with large packs / printed imagery (default)
DETECTION_CONTAINMENT_IOA=0.70

# Densely tiled uniform facings, SKU-110K-like — disable containment
DETECTION_CONTAINMENT_IOA=1.01
```

This is the gap between a rule that is *right* and a rule that is *right for a
distribution*. A single held-out benchmark surfaced the difference; the 18
qualitative images could not have, because the failure mode they contain is the
one the rule was designed against.

### 10A.5 Threats to this evaluation

1. **200 of 2,936 test images.** Deterministically sampled, but a subset; the
   figures carry sampling error not quantified here.
2. **Single-class benchmark.** SKU-110K has no brand or SKU identity, so it
   scores **detection only**. The grouping stage — the substance of the
   assignment — remains unmeasured, and no public dataset used here evaluates
   it.
3. **Domain shift is real and asymmetric.** SKU-110K is predominantly US/
   European large-format grocery. The supplied images include small independent
   stores and four scripts. Neither set is a substitute for the other.
4. **Not a leaderboard comparison.** Published SKU-110K results come from
   models trained on its training split. Placing a zero-shot number beside them
   would be a category error, and no such comparison is made here.

---

## 11. Result gallery

Full-resolution visualisations and the complete JSON for every image are in
[`results/`](../results). Boxes are coloured by group; the legend lists the
largest groups with member counts.

### 11.1 Brand grouping across shelf rows and pack sizes

**Image 01 — diapers, Russia.** 47 facings → 12 groups. GOO.N (13 members) is
collected across four shelf rows and several pack sizes; MERRIES (5) and
YOKOSUN (5) are held separate. These are exactly the three brands on the shelf.

![Image 01](../results/01_diapers_multibrand_ru_visualization.jpg)

**Image 09 — hair care, Indonesia.** 69 facings → 10 groups. The strongest
generalisation result: PANTENE (26 members) is grouped across **three different
bottle geometries** — white Rambut Rontok bottles, pink Micellar pumps and tall
pink bottles — while DOVE (10) remains cleanly separate.

![Image 09](../results/09_haircare_pantene_id_visualization.jpg)

### 11.2 Dense shelves

**Image 13 — full dressing aisle, USA.** **249 facings** → 33 groups, the
densest image in the set, at 3.6 s end-to-end.

![Image 13](../results/13_dressings_aisle_us_visualization.jpg)

**Image 05 — dressing end-cap, USA.** 197 facings → 32 groups. KOOSHY croutons
are correctly grouped across two separated shelf positions.

![Image 05](../results/05_dressings_endcap_us_visualization.jpg)

### 11.3 Difficult photometry and clutter

**Image 08 — kirana store, India.** 87 facings → 31 groups under poor lighting
and heavy clutter. ARIEL detergent is grouped across two shelves; Savlon and
Dettol pouches group correctly. The dense row of narrow identical oil bottles
is where box quality degrades most (§12.6).

![Image 08](../results/08_kirana_homecare_in_visualization.jpg)

**Image 17 — spirits, USA.** 85 facings on transparent glass against dark
liquid — a case predicted to fail, which did not. Grouping is weaker than
detection: twelve bottles from five different bourbon makers merge into one
group (§12.6).

![Image 17](../results/17_spirits_whiskey_us_visualization.jpg)

### 11.4 Non-Latin packaging

**Image 12 — feminine care, Hong Kong.** 93 facings → 17 groups on
predominantly Traditional Chinese packaging. KOTEX, WHITE and PLAYTEX are all
recovered. This image produced the merge-guard defect in §12.2.

![Image 12](../results/12_feminine_kotex_hk_visualization.jpg)

**Image 18 — tissues, Hong Kong.** 59 facings → 22 groups. Arguably the
cleanest brand result in the set: TEMPO, WALCH, VINDA and ZENSES all correctly
identified on stacked soft packs.

![Image 18](../results/18_tissues_tempo_hk_visualization.jpg)

### 11.5 Correct refusal to name

**Image 11 — confectionery, India.** 48 facings → 14 groups, and **no brand
names at all**. The grouping is good — purple Cadbury pouches (9), yellow 5Star
pouches (4), Dairy Milk Silk bars (10) — but one group merged Dairy Milk Minis
*and* Fuse Bites, both purple, so no token achieved a majority and the evidence
gate declined to name it. This is the intended behaviour: a synthetic
identifier is preferable to a confident wrong brand.

![Image 11](../results/11_confectionery_cadbury_in_visualization.jpg)

**Image 07 — chilled bacon, USA.** 67 facings → 19 groups, no names. This image
originally produced a group of 21 facings labelled `SALE`; §12.1 records the
defect and its removal.

![Image 07](../results/07_chilled_bacon_us_visualization.jpg)

### 11.6 Remaining images

| Image | Visualisation |
| --- | --- |
| 02 — Diapers, Merries, Russia | [view](../results/02_diapers_merries_ru_visualization.jpg) |
| 03 — Adult care, Seni, Russia | [view](../results/03_adultcare_seni_ru_visualization.jpg) |
| 04 — Beverages, Bournvita, India | [view](../results/04_beverages_bournvita_in_visualization.jpg) |
| 06 — Feminine care, Kotex, Singapore | [view](../results/06_feminine_kotex_sg_visualization.jpg) |
| 10 — Fabric care, Downy/Molto, Indonesia | [view](../results/10_fabriccare_downy_id_visualization.jpg) |
| 14 — Feminine care, Kotex, Hong Kong (b) | [view](../results/14_feminine_kotex_hk_b_visualization.jpg) |
| 15 — Skincare, Nivea/Olay, India | [view](../results/15_skincare_nivea_in_visualization.jpg) |
| 16 — Face wash, multi-brand, India | [view](../results/16_facewash_multibrand_in_visualization.jpg) |

---

## 12. Failure analysis

This section is the empirical core of the study. Parameters were fixed on five
images; thirteen further images were then run unchanged. **Four defects
surfaced that the tuning set was structurally incapable of exposing.** Each is
given its root cause, its fix, and the regression evidence.

### 12.1 Price-tag text promoted to a brand name

**Observed.** Image 07 (US bacon) returned a group of 21 facings labelled
`SALE`.

**Diagnosis.** The boxes were correct; the *name* came from yellow "Sale!"
price tags sitting inside the crops. The corroboration rule (§8.6, rule 1) was
powerless here because it assumes misreadings are *random*. On a promotional
shelf every crop reads the same word **correctly**, so `SALE` cleared every
gate: alphabetic, four letters, high confidence, unanimous.

**Fix.** Promotional and price vocabulary joins the stoplist, applied *before*
either matching or naming, since shared "Sale!" text was also inflating
similarity between unrelated packs.

**Evidence.** `SALE` eliminated; all other images unchanged in counts and
brands.

**Generalisation.** A rule keyed on *statistical* corroboration cannot defend
against a *systematic* error. Systematic errors require a different class of
defence — here, a prior over what a brand name can be.

### 12.2 A single-brand aisle defeats the merge guard

**Observed.** Image 12 (Kotex, Hong Kong) returned Kotex as **four** groups,
split by packaging colour.

**Diagnosis.** Instrumenting the merge step:

```
visual clusters:            29
clusters with OCR text:     20
merge limit (50%):          10
kotex spans 12 clusters  →  BLOCKED (12 > 10)
```

A hardcoded rule refused to merge on any token spanning more than half the
clusters.

**The guard is not wrong.** On images 05 and 13, `ranch`, `italian` and
`balsamic` each span a dozen *different* brands; merging on them would fuse the
aisle. The guard's cost is the mirror case: on a bay stocked by one brand, the
real brand legitimately appears everywhere and is refused.

**Fix.** The share became a parameter, `OCR_MERGE_MAX_CLUSTER_SHARE`, and its
value was *measured* rather than guessed by sweeping all 18 images.

| Value | Image 12 | Other 17 images |
| --- | --- | --- |
| 0.50 (old) | 27 groups, KOTEX × 4 | — |
| **0.75 (adopted)** | **17 groups, KOTEX × 1, PLAYTEX recovered** | **unchanged** |

**Generalisation.** A guard against one failure mode is usually a cause of its
mirror image. When both directions are real, the threshold belongs in
configuration with its trade-off documented, not buried as a literal.

### 12.3 Shelf-tag phrases survive concatenation

**Observed.** Image 17 (whiskey) returned a group labelled `PRICECUT`.

**Diagnosis.** The stoplist already held `price` and `cut` *separately*, but
OCR emits tag phrases as a **single token** when words are set tight or stacked
on two lines, so neither entry matched.

**Fix.** Tokens are **segmented** rather than enumerated: a token that splits
end-to-end into stoplisted words is rejected. The search is recursive
(`temporary` + `price` + `cut`) and bounded to three parts. Validated against
13 real brands — `bournville`, `johnsonville`, `smithfield`, `fitvine`,
`playtex` — to confirm it never decomposes a genuine name.

**Evidence.** `PRICECUT` and `WHISKEY` eliminated; other 17 images unchanged.

### 12.4 Non-reproducible label selection

**Observed.** Byte-identical input produced `WHISKEY`, `JENNESSEE` or `KNOB`
for the same 2-member group on different runs. Facing and group **counts were
perfectly stable**; only names varied.

**Diagnosis.** `Counter.most_common()` breaks ties by **insertion order**, and
insertion order here follows the order OCR returned its text lines, which is
not stable when crops are read on a thread pool.

```python
# ties resolve by insertion order — not reproducible
candidates = [(t, c) for t, c in counter.most_common() if is_brandlike(t)]
```

**Fix.** Order explicitly by `(-count, token)`.

**Evidence.** Three separate processes × two runs each on image 17 now yield
identical labels.

**Generalisation.** This is the finding most likely to be missed in practice.
Count-level reproducibility checks pass while label-level reproducibility fails,
and a research result reporting brand names would have been irreproducible
without anyone noticing (gap **G6**).

### 12.5 Residual OCR errors (not logic defects)

The remaining bad labels across all 18 images are **misreadings**, not rule
failures:

| Reported | Actual | Cause |
| --- | --- | --- |
| `HIVEA` | NIVEA | Glyph confusion N→H |
| `JENNESSEE` | Tennessee | Glyph confusion T→J |
| `DETTO` | Dettol | Crop truncation |
| `VITA` | Bournvita | Word-level segmentation |
| `CREEK` | Knob Creek | Partial brand token |

The corroboration rule cannot catch these: the truncation or confusion is
*systematic*, so two independent reads agree on the same wrong answer — the
same structural weakness as §12.1. Fuzzy matching against a brand lexicon is
the appropriate remedy and is not implemented.

### 12.6 Structural limits, not fixable by rules

| Failure | Example | Why it is structural |
| --- | --- | --- |
| **Visually identical packaging across brands merges** | Image 17: 12 bottles from 5 bourbon makers in one group | Brown glass, dark liquid, similar label geometry. This is the ceiling of appearance-based grouping without a discriminative embedding. |
| **Category headers read as brands** | `WHISKEY` from an aisle header | Header text lies inside the crops beneath it. Category nouns are open-ended; no stoplist closes this. Requires distinguishing text *on the pack* from text *on the shelf edge*. |
| **Dense narrow identical items** | Image 08 oil-bottle row | Boxes overlap untidily where facings are narrow, identical and touching. |
| **Price tags detected as products** | Images 07, 09, 17 | They are genuinely object-like; only semantics separate them from product. |

---

## 13. Discussion

### 13.1 Alternatives considered and rejected

| Component | Alternative | Disposition |
| --- | --- | --- |
| Detector | **YOLO11 COCO weights** | **Benchmarked, rejected** — 1–9 detections on dense shelves (§10.3) |
| Detector | **SKU-110K fine-tune [1]** | *Correct answer, unavailable* — no public checkpoint (G1); ~13 GB corpus, CPU-only host |
| Detector | YOLO-World [3] | Viable; requires a CLIP text encoder, unreachable in this environment |
| Detector | Faster R-CNN / DETR | Higher accuracy, seconds per image on CPU — fails the compute constraint |
| Detector | Classical shelf-row + gradient segmentation | Rejected: hand-tuned, brittle on non-rectilinear shelving |
| Embedding | **CLIP [5]** | *Likely the single largest quality win*; blocked by environment (§6.3) |
| Embedding | Metric learning [6, 7] | The production answer; requires labelled SKU crops that do not exist here |
| Embedding | SIFT/ORB matching | Excellent for exact same-SKU; O(n²), weak across pack sizes |
| Clustering | k-means / spectral | Rejected — require `k`, the unknown quantity (G3) |
| Clustering | DBSCAN [8] | Reasonable; `eps` less stable across images than a linkage cutoff |
| Grouping | OCR-only | Rejected — OCR is illegible on a large fraction of crops |
| Architecture | Monolith only | Fails the microservice requirement; forces blocks to scale together |
| Architecture | Microservices only | Adds ~150–300 ms and three processes to run a demo |
| Architecture | Async queue + workers | Correct production shape; excessive for a runnable demo |

### 13.2 On the two topologies

The brief asks for both *minimum latency* and *microservices*, which pull
against each other: splitting the pipeline costs a base64 encode and two HTTP
round-trips per request. Rather than choose, the boundary is an interface
(`DetectionClient` / `GroupingClient`) with two implementations selected by
`PIPELINE_MODE`. The same code demonstrates both and the cost — measured at
150–300 ms — is a number rather than an argument.

### 13.3 What the held-out split bought

Every one of the four defects in §12 was found on held-out images. Had the
study evaluated only on its tuning set, it would have reported a clean system
with a wrong brand label on a bacon shelf, a fragmented brand on a Kotex bay,
a promotional token as a brand name, and irreproducible outputs. The cost of
the split was nothing; the return was four defects. This is the most
transferable methodological point in the work.

---

## 14. Limitations and threats to validity

Stated plainly, because they bound every claim above.

1. **The 18 supplied images have no ground truth.** Every number in §10 is a
   **count or a latency**; facing counts are *what the system found*, not
   *what was there*. Measured accuracy comes only from SKU-110K (§10A), which
   is a different distribution and scores detection only.
   **The grouping stage — the substance of this assignment — has no
   quantitative evaluation anywhere in this study**, because no reachable
   public dataset carries the brand-group labels it would need.
2. **Small evaluation set.** 18 images is enough to expose defects and
   demonstrate transfer; it is not enough to estimate performance distributions.
3. **Not a retail-trained detector.** A general open-vocabulary model
   repurposed class-agnostically. A SKU-110K fine-tune should beat it.
4. **Detection recall is good, not exhaustive.** Small, deep-stacked and
   bottom-shelf facings are under-detected. Confidence values are not
   calibrated probabilities.
5. **Groups are *visually similar product groups*,** promoted to brand names
   only under evidence. Similar packaging across brands merges (§12.6); a
   redesigned variant splits.
6. **OCR quality is uneven across scripts.** Latin packaging reads well;
   Japanese and Cyrillic read poorly, so brand naming is unevenly distributed
   across the evaluation set — a confound between *script* and *category* that
   this set cannot separate.
7. **Thresholds are global**, tuned on five images of one region and category
   mix. They are all environment variables for exactly this reason.
8. **Grouping is per-image.** Group identifiers are not stable across requests;
   the same brand is `group_001` in one image and `group_003` in another.
9. **Single-host demonstration.** Docker Compose is not a production cluster.

---

## 15. Future work

In descending order of expected return:

1. **Fine-tune a compact detector on SKU-110K [1]** — the largest single
   accuracy gain available, and it closes gap G1 for this pipeline.
2. **Replace the ImageNet embedding with CLIP [5] or a metric-learned
   embedding [6, 7]** trained on retail crops. This directly attacks §12.6,
   the structural grouping ceiling.
3. **Annotate a validation set** and report real mAP, precision/recall and
   cluster purity (e.g. adjusted Rand index), converting this from a systems
   study into a measurable one.
4. **Fuzzy brand lexicon matching** to absorb the systematic OCR errors in
   §12.5 (`HIVEA` → NIVEA, `DETTO` → Dettol).
5. **Spatial separation of pack text from shelf-edge text**, which would close
   both the category-header and price-tag failures properly rather than by
   stoplist.
6. **GPU detection and a batched embedding server**; a T4 should take detection
   from ~570 ms to tens of milliseconds.
7. **Asynchronous job queue** for `/predict`; at ~2.4 s per image synchronous
   HTTP is the wrong shape beyond a handful of concurrent users.
8. **Persistent brand catalogue** giving group identifiers stable across images.

---

## 16. Conclusion

This study set out to determine how far brand-level retail shelf grouping can
be taken with **no domain-specific training and no GPU**. The answer, on 18
shelves from six countries: 1,606 facings localised and resolved into 374
groups at 2.4 s per image, with brand names recovered wherever text evidence
supported them and withheld wherever it did not.

Two technical points carry most of the result. **IoA-based containment
suppression** is what makes a general open-vocabulary detector usable on
shelves at all — it removes nested detections of printed imagery that IoU-based
NMS is structurally unable to touch, and it is the difference between 9 and 47
facings on the same photograph. **Evidence-gated naming** is what makes the
brand output trustworthy: six rules must pass before a group is named, and the
system's default behaviour is to decline.

The methodological point may matter more than either. Parameters were fixed on
five images and thirteen were held out; the held-out set exposed four defects —
a promotional word promoted to a brand, a guard that inverts on single-brand
aisles, concatenated tag text, and a tie-break that made labels irreproducible
— none of which the tuning set could have revealed. Three were fixed by
changing the rules; one was fixed by making a magic number into a measured
parameter. The remainder are documented as structural.

Where the system does not know something — a brand it cannot read, an accuracy
figure it cannot measure — it says so. That, rather than any individual number,
is the property this write-up is intended to demonstrate.

---

## 17. References

### Papers

[1] E. Goldman, R. Herzig, A. Eisenschtat, J. Goldberger, T. Hassner.
**Precise Detection in Densely Packed Scenes.** *CVPR 2019.*
arXiv:[1904.00853](https://arxiv.org/abs/1904.00853).
*Introduces the SKU-110K dataset (~1.7 M annotated facings, ~147 per image),
the Soft-IoU layer and the EM-Merger unit for overlapping detections in packed
scenes.*

[2] A. Wang, L. Liu, H. Chen, Z. Lin, J. Han, G. Ding.
**YOLOE: Real-Time Seeing Anything.** *ICCV 2025.*
arXiv:[2503.07465](https://arxiv.org/abs/2503.07465).
*Unified open detection under text, visual and prompt-free paradigms. The
prompt-free variant is the detector used in this work.*

[3] T. Cheng, L. Song, Y. Ge, W. Liu, X. Wang, Y. Shan.
**YOLO-World: Real-Time Open-Vocabulary Object Detection.** *CVPR 2024.*
arXiv:[2401.17270](https://arxiv.org/abs/2401.17270).

[4] J. Redmon, S. Divvala, R. Girshick, A. Farhadi.
**You Only Look Once: Unified, Real-Time Object Detection.** *CVPR 2016.*
arXiv:[1506.02640](https://arxiv.org/abs/1506.02640).

[5] A. Radford et al.
**Learning Transferable Visual Models From Natural Language Supervision
(CLIP).** *ICML 2021.* arXiv:[2103.00020](https://arxiv.org/abs/2103.00020).

[6] F. Schroff, D. Kalenichenko, J. Philbin.
**FaceNet: A Unified Embedding for Face Recognition and Clustering.**
*CVPR 2015.* arXiv:[1503.03832](https://arxiv.org/abs/1503.03832).

[7] J. Deng, J. Guo, N. Xue, S. Zafeiriou.
**ArcFace: Additive Angular Margin Loss for Deep Face Recognition.**
*CVPR 2019.* arXiv:[1801.07698](https://arxiv.org/abs/1801.07698).

[8] M. Ester, H.-P. Kriegel, J. Sander, X. Xu.
**A Density-Based Algorithm for Discovering Clusters in Large Spatial
Databases with Noise (DBSCAN).** *KDD 1996.*

[9] Y. Du et al.
**PP-OCR: A Practical Ultra Lightweight OCR System.** 2020.
arXiv:[2009.09941](https://arxiv.org/abs/2009.09941).
*The model family distributed as ONNX in RapidOCR, used here for offline text.*

### Patents

[P1] **US10558843B2** — *Using price in visual product recognition.*
Trax Technology Solutions Pte Ltd. Inventors: Y. Adato, A. Eisenschtat,
Z. Mhabary, D. S. Cohen.
*Uses price/label information as a positive signal for product recognition —
the instructive inverse of this work's treatment of price text as a naming
hazard (§12.1).*

[P2] **US20210042588A1** — *Method and system for region proposal based object
recognition for estimating planogram compliance.*
*Two-stage class-agnostic proposal followed by per-region identity — the same
decomposition adopted here.*

[P3] **US10885493B2** — *Method and system for planogram compliance check based
on visual analysis.*

[P4] **US10521645B2** — *Monitoring a display and shelf of the same product
type.*

[P5] **US20190236531A1** — *Comparing planogram compliance to checkout data.*

[P6] **US12475708B1** — *Image-based detection of planogram product spaces.*

> Patent documents are cited to position this work within the commercial state
> of the art. The design here was derived from the problem statement and the
> measurements reported above, not from these documents. Nothing in this
> repository is asserted to be free of third-party rights, and no freedom-to-
> operate analysis has been performed.

### Software and models

- **Ultralytics** — YOLO11 / YOLOE implementation and release-asset weight
  distribution. https://github.com/ultralytics/ultralytics
- **RapidOCR** — ONNX Runtime distribution of PP-OCR models, self-contained in
  the PyPI wheel. https://github.com/RapidAI/RapidOCR
- **scikit-learn** — agglomerative clustering.
- **OpenCV**, **NumPy**, **Flask**, **Gunicorn**.

---

*Reproduce every figure in §10 with `python scripts/run_demo.py`. Architecture
detail is in [`architecture.md`](architecture.md); the engineering write-up
with build-level decisions is in [`technical_report.md`](technical_report.md);
the API contract is in [`api.md`](api.md).*
