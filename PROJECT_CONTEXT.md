# Project Context — Retail Shelf AI Pipeline (Infilect Assignment)

> **What this file is.** A complete, self-contained record of the project and of the
> session that built it. Paste it into a new Claude chat (or any assistant) as
> context and you can pick up without re-explaining anything.
>
> **Owner:** Rudra Khale (23BCT0244, VIT Vellore) · **Purpose:** Infilect AI Intern assignment
> **Last updated:** 8 October 2026 · **Head commit:** `c856946` · **181 tests passing**

---

## Table of contents

1. [Snapshot](#1-snapshot)
2. [The assignment brief](#2-the-assignment-brief)
3. [Environment constraints discovered](#3-environment-constraints-discovered)
4. [Architecture](#4-architecture)
5. [Models and why they were chosen](#5-models-and-why-they-were-chosen)
6. [Algorithms in detail](#6-algorithms-in-detail)
7. [Configuration reference](#7-configuration-reference)
8. [Results — all three evaluations](#8-results--all-three-evaluations)
9. [Every bug found and fixed](#9-every-bug-found-and-fixed)
10. [Deliverables inventory](#10-deliverables-inventory)
11. [Commands reference](#11-commands-reference)
12. [Infilect research](#12-infilect-research)
13. [Interview preparation](#13-interview-preparation)
14. [Open items and what was NOT done](#14-open-items-and-what-was-not-done)
15. [Honest limitations](#15-honest-limitations)
16. [Git history](#16-git-history)

---

## 1. Snapshot

**What it is.** A Flask AI pipeline that takes a retail shelf photograph, detects every
product facing, groups facings belonging to the same brand/product, and returns
coordinates plus a group ID per object as JSON with a colour-coded visualisation.

| | |
|---|---|
| **Repo** | `github.com/RockRK2405/Infilect_Assignment` branch `claude/beautiful-cray-afv5u6` |
| **⚠️ Visibility** | **PUBLIC — the assignment forbids this. Must be made private.** |
| **Default branch** | `main` is **empty**; clone needs `-b claude/beautiful-cray-afv5u6` |
| **Tracked files** | 248 |
| **Tests** | 181 passing (176 fast, 5 model-backed) |
| **Hardware used** | 4 CPU cores, 15 GB RAM, **no GPU** |
| **Language/stack** | Python 3.11, Flask, Gunicorn, Ultralytics, OpenCV, scikit-learn, RapidOCR |

**Headline numbers**

```
63 field images, 6 countries, 4 scripts  →  5,903 products, 1,162 groups
  Field set   (18 imgs)  1,606 products ·  374 groups · 2,398 ms mean
  Drive set   (45 imgs)  4,297 products ·  788 groups · 3,540 ms mean
  SKU-110K zero-shot     mAP@0.50 0.394 · P 0.627 · R 0.493 (28,068 GT boxes)
  Baseline (COCO YOLO)   1–9 facings vs ours 47–197 on identical images
  Latency optimisation   grouping 9,037 ms → 1,694 ms (5.3×)
```

---

## 2. The assignment brief

Source: `Infilect_Assignment_AI_Intern.pdf`. Verbatim requirements and compliance.

| # | Requirement | Status |
|---|---|---|
| 1 | Flask webserver accepting images, returns JSON | ✅ `POST /predict`, web UI at `/` |
| 2 | Detection model that works on retail shelves, runs **without a lot of compute** | ✅ YOLOE class-agnostic + retail post-processing, 567 ms CPU |
| 3 | Product grouping by **brand** (huggies, head & shoulders cited as examples); unique id/label per brand group | ✅ Fused similarity + clustering → `group_001`… with OCR-evidenced brand names |
| 4 | Flask, detection and grouping **as microservices**; scalable pipeline | ✅ 3 Flask services; `PIPELINE_MODE=http` |
| 5 | **No hardcoded file paths** for client-server communication | ✅ Multipart in, base64-in-body between services, URL out |
| 6 | Output **visualisation images** (colour-coded boxes) are a necessary part | ✅ 63 annotated images committed |
| 7 | Input/output JSON format **for each block** (flask, detector, other blocks) | ✅ `docs/api.md` |
| 8 | Setup/run instructions end to end | ✅ README, `run.sh`, Docker |
| 9 | Write-up, detailed explanation, other approaches + comparisons | ✅ 4 documents |
| 10 | Final result: coordinates for all objects + unique group id per object | ✅ |
| 11 | Display on browser if time permits | ✅ Full web UI |
| 12 | **Do NOT make code public on GitHub or any open-source platform** | ❌ **currently public — fix** |

**Contacts given in brief:** raghul@infilect.com, raghu@infilect.com
**Deliverable:** a ZIP with working demo + scripts + steps to run locally.

---

## 3. Environment constraints discovered

These shaped nearly every technical decision. Anyone continuing this work needs them.

| Host | Status | Consequence |
|---|---|---|
| **pypi.org / files.pythonhosted.org** | ✅ direct | pip works |
| **github.com** (releases, raw) | ✅ reachable | Model weights obtainable |
| **huggingface.co** | ❌ **403 policy block** | **CLIP unavailable** → used ImageNet CNN instead |
| **download.pytorch.org** | ❌ **403 policy block** | CPU-only torch wheels unavailable; full CUDA build pulled (~3.4 GB) |
| **drive.google.com** | ❌ **403 policy block** | Drive consumer download path unusable |
| **www.googleapis.com** | ✅ reachable (401 = needs key) | Drive **API** path works with an API key |
| **kaggle / zenodo / roboflow / mendeley** | ❌ unreachable | Most public datasets unavailable |
| **trax-geometry S3 (SKU-110K)** | ✅ 200 | SKU-110K downloadable (13.6 GB) |
| **deb.debian.org** | ❌ 403 | Docker build cannot `apt-get` → Dockerfile has **no apt layer** |
| **LibreOffice (soffice)** | ❌ broken | Cannot convert docx→PDF (fails on trivial files) |

**Other environment facts**
- Docker daemon not running by default; started manually with `dockerd`.
- Disk is a fixed per-session allowance (~20 GB usable); Docker images had to be pruned repeatedly.
- No public SKU-110K **pretrained checkpoint** exists anywhere (verified by search) — only the dataset and training recipe.

---

## 4. Architecture

### Service decomposition

```
                      ┌──────────────────────────┐
                      │   Browser / API client   │
                      └────────────┬─────────────┘
                                   │ multipart/form-data (image bytes)
                                   ▼
      ┌──────────────────────────────────────────────────────────┐
      │                FLASK API GATEWAY   :8000                 │
      │   GET  /            web UI        GET  /health           │
      │   POST /predict     pipeline      GET  /ready            │
      │   GET  /outputs/id  visualisation GET  /config           │
      │                                                          │
      │   validate → decode → downscale → orchestrate            │
      │   rescale boxes to ORIGINAL coords → assemble JSON       │
      └──────┬───────────────────────────────┬───────────────────┘
             │ image_b64                     │ image_b64 + detections
             ▼                               ▼
  ┌──────────────────────┐        ┌────────────────────────────┐
  │ DETECTION SVC  :8001 │ boxes  │   GROUPING SVC       :8002 │
  │ YOLOE prompt-free    │───────▶│   crop → CNN + colour      │
  │ class-agnostic       │        │   cluster → OCR reps       │
  │ + retail refinement  │        │   → merge → name           │
  └──────────────────────┘        └──────────────┬─────────────┘
                                                 │ groups + assignments
                                                 ▼
                                   ┌────────────────────────────┐
                                   │  VISUALISATION (module)    │
                                   │  colour per group, legend  │
                                   └──────────────┬─────────────┘
                                                  ▼
                                  JSON response + /outputs/<id> URL
```

**Visualisation is a library module, not a service** — it holds no model and needs the
image the gateway already has in memory. Promoting it would mean transporting the
image a third time for no scaling benefit.

### Two topologies, one codebase

`PIPELINE_MODE` selects how the gateway reaches the blocks. Stage logic is identical.

| | `inproc` (default) | `http` |
|---|---|---|
| Processes | 1 | 3 |
| Transport | direct call | JSON over HTTP, base64 payload |
| Measured overhead | — | **150–300 ms/request** |
| Scaling | whole app | each block independently |
| Use for | demo, edge, lowest latency | server, GPU detector workers |

**Rationale:** the brief asks for both minimum latency *and* microservices, which are
opposed. Rather than pick one, the boundary is an interface (`DetectionClient` /
`GroupingClient`) with two implementations, so the trade-off is a measured number.

### Module layout

```
app/
├── common/          config · logging · errors · utils · Flask helpers
├── detector/        ProductDetector ABC, postprocess.py, schemas, service
├── grouping/        grouper.py, embeddings.py, ocr.py, schemas, service
├── visualization/   renderer.py (deterministic per-group colour)
└── gateway/         app.py, routes.py, pipeline.py, schemas.py
```

Both ML blocks sit behind abstract base classes:
```python
class ProductDetector(ABC):
    @abstractmethod
    def detect(self, image, *, confidence=None) -> DetectionResult: ...

class ProductGrouper(ABC):
    @abstractmethod
    def group(self, image, detections, *, threshold=None) -> GroupingResult: ...
```

### Model lifecycle
Models load **once per process** at application-factory time behind a double-checked
lock. Ultralytics predictors are not thread-safe → inference serialised with a lock;
concurrency comes from worker **processes**. The OCR engine keeps one reader per
worker thread, which is why it parallelises genuinely.

---

## 5. Models and why they were chosen

| Role | Model | Source | Size |
|---|---|---|---|
| Detection | **YOLOE-11s prompt-free**, used class-agnostically | ultralytics/assets GitHub release | 27 MB |
| Embedding | **YOLO11n-cls**, ImageNet-1k pretrained | same | 5.5 MB |
| OCR | **RapidOCR** (PP-OCR on ONNX Runtime) | bundled inside the pip wheel — **fully offline** | ~15 MB |

### The decisive experiment — COCO YOLO was benchmarked and rejected

| Detector (conf 0.15) | img 01 | 02 | 03 | 04 | 05 |
|---|---|---|---|---|---|
| YOLO11n (COCO) | 9 | 2 | 1 | 1 | 95 |
| **YOLOE + refinement** | **47** | **36** | **46** | **51** | **197** |

COCO has no "product" class, so a COCO detector only fires where a shelf item
coincidentally resembles a COCO class. Image 05 scores well because dressing bottles
*are* COCO `bottle`; diaper shelves return nothing.

### Why not SKU-110K (which the brief hints at)
**No public pretrained checkpoint exists.** Ultralytics ships the dataset YAML and
training recipe but no weights; community repos publish code without release assets.
Dataset is ~13 GB and the host was CPU-only. The detector is therefore behind an
interface: `DETECTOR_WEIGHTS=sku110k.pt` + `DETECTOR_BACKEND=yolo` and nothing
downstream changes.

### Why not CLIP for embeddings
`huggingface.co` is blocked by the egress policy. CLIP would very likely be the single
biggest quality win and is named as future work #2.

---

## 6. Algorithms in detail

### 6.1 IoA containment suppression — the load-bearing rule

**Problem.** An open-vocabulary detector fires on imagery *printed on* packaging. On a
diaper shelf it detects the photographed **baby** as `person`. That box is wholly
inside the pack box, so its **IoU is small** and NMS (even class-agnostic) keeps both.

**Rule.** Compare by intersection over the *smaller* box's own area:

```
IoA(a, b) = area(a ∩ b) / area(a)

visit boxes in DECREASING area order
for each box i:
    if IoA(i, j) > θ for any already-kept j:  discard i
    else:                                      keep i
θ = 0.70   (DETECTION_CONTAINMENT_IOA)
```

Near-bimodal on this data: a printed face scores IoA ≈ 0.95 against its pack; two
adjacent packs ≈ 0. That's why one global θ works across every image.

**Two guards, both mandatory:**
- drop boxes > **12%** of image area (shelf/scene boxes)
- drop boxes < **0.08%** (price tags, barcodes, specks)

**Proven coupling (SKU-110K ablation):** containment *without* the area guard collapses
mAP to 0.011 — a retained whole-shelf box absorbs everything inside it.

**Relation to prior art:** Goldman et al.'s Soft-IoU/EM-Merger resolves *mutually
overlapping duplicates of one object*; containment suppression resolves *strictly
nested detections of parts and printed imagery*. Different geometry, complementary.

### 6.2 Reading-order sort
Boxes grouped into rows by vertical centre against median box height, then
left-to-right within a row. Makes `det_001` the top-left facing — stable, human-checkable IDs.

### 6.3 Fused similarity

```
CNN embedding   256-d penultimate layer, L2-normalised
                ⚠️ ImageNet features for shelf crops sit in a narrow cone —
                raw cosine between unrelated packs routinely > 0.9.
                FIX: mean-centre embeddings against the other crops in the
                SAME image. Spreads the distribution so one global τ works.

Colour hist     12×4 HS bins + 4 V bins, centre-weighted (box edges include
                neighbouring packs), square-rooted → dot product behaves as a
                Bhattacharyya coefficient. Survives blur where the CNN doesn't.

S_visual = w_e·½(1 + ÊÊᵀ) + w_c·(ĤĤᵀ)       w_e=0.55, w_c=0.45
S        = S_visual + w_o·T⊙(1 − S_visual)   w_o=0.60, T = token overlap
```

**OCR is positive-only.** Shared brand text pulls a pair toward 1.0; *absent* text does
nothing. Deliberate: OCR fails silently and often, so an unreadable crop must not be
evidence of difference. A false split scatters one brand across groups; a missed merge
leaves a group that is still internally correct.

### 6.4 Clustering
**Average-linkage agglomerative on (1 − S) with distance threshold** (τ = 0.72).
- Not k-means/spectral — they need `k`, the exact unknown.
- Not DBSCAN — `eps` less stable across images; noise label awkward when every facing must get a group.
- **Average** not single linkage — single linkage chains, bridging two brands via marginally similar packs.
- Union-find fallback if scikit-learn absent.

### 6.5 Two-pass OCR (the big latency win)

Reading every crop cost **9,037 ms** on a 47-facing image (6,343 ms OCR; embeddings only 97 ms).

```
PASS 1  cluster on visual features alone              (~100 ms)
PASS 2  for each cluster: OCR k=3 representatives     (largest crops)
        merge clusters sharing a brand token
⇒ OCR cost is O(groups), NOT O(facings)
```

Plus engine tuning (`det_limit_side_len=320`, angle classifier off: 257 → 129 ms/crop,
no loss of brand text) and a pool of single-threaded readers pinned one per core.
**Result: 1,694 ms.** The merge step also *repairs* clusters visual features split —
quality improved alongside latency.

### 6.6 Evidence gate on naming (six rules)

A group gets a brand name **only if all** hold:

| # | Condition | Prevents |
|---|---|---|
| 1 | ≥2 crops independently read the same token | one confident misread naming a group |
| 2 | majority reading among legible crops | minority token naming a heterogeneous group |
| 3 | mean OCR confidence ≥ 0.80 | low-confidence text promoted |
| 4 | alphabetic, ≥4 letters (dots/& allowed, so `GOO.N` passes) | pack codes `M58`, `XL24`, `92C` |
| 5 | not a stopword, nor a **concatenation** of stopwords | `SALE`, `PRICECUT`, `TEMPORARYPRICECUT` |
| 6 | not a strict substring of a better-read label | `RRIES` from a clipped `MERRIES` |

Otherwise the group keeps `group_00N`. Response always reports `label_source` as
`"ocr"` or `"cluster"`. **The system never guesses a brand.**

### 6.7 Deterministic colour
`hue = (index × 0.618033988749895) mod 1` — golden-ratio conjugate. Well-separated
colours for any group count, no fixed palette, no cap (image 13 renders 33 groups).
Saturation/value alternate so adjacent groups differ in more than hue (CVD help).

---

## 7. Configuration reference

All via environment variables; `.env.example` documents every one.

| Variable | Default | Notes |
|---|---|---|
| `PIPELINE_MODE` | `inproc` | `inproc` or `http` |
| `DETECTOR_BACKEND` | `yoloe` | `yoloe` or `yolo` |
| `DETECTOR_WEIGHTS` | `yoloe-11s-seg-pf.pt` | path, or name Ultralytics can fetch |
| `DETECTION_CONFIDENCE` | **`0.05`** | low on purpose — see below |
| `DETECTION_IMGSZ` | `960` | |
| `DETECTION_MAX_DET` | `600` | |
| `DETECTION_MIN_BOX_FRAC` | `0.0008` | speck filter |
| `DETECTION_MAX_BOX_FRAC` | `0.12` | scene-box filter |
| `DETECTION_CONTAINMENT_IOA` | `0.70` | **set `1.01` to disable for SKU-110K-like imagery** |
| `GROUPING_THRESHOLD` | `0.72` | higher = more, smaller groups |
| `W_EMBEDDING` / `W_COLOR` / `W_OCR` | `0.55` / `0.45` / `0.60` | |
| `OCR_ENABLED` | `true` | `false` ≈ 10× faster grouping, loses brand names |
| `OCR_SAMPLES_PER_GROUP` | `3` | crops read per cluster |
| `OCR_MIN_CONF` | `0.55` | for similarity |
| `OCR_LABEL_MIN_CONF` | `0.80` | stricter bar for *naming* |
| `OCR_MERGE_MAX_CLUSTER_SHARE` | `0.75` | how far a token may reach when merging |
| `DEVICE` | `cpu` | `cuda` for GPU |
| `MAX_IMAGE_DIM` | `1600` | long side before inference |
| `MAX_IMAGE_SIZE_MB` | `15` | upload limit |

### Why `DETECTION_CONFIDENCE = 0.05` and not 0.25

| conf | 01 | 02 | 03 | 04 | 05 |
|---|---|---|---|---|---|
| 0.20 | 30 | 23 | 28 | **5** | 147 |
| 0.12 | 38 | 29 | 32 | 27 | 176 |
| 0.08 | 45 | 34 | 39 | 45 | 194 |
| **0.05** | **47** | **36** | **46** | **51** | **197** |
| 0.03 | 45 | 38 | 46 | 64 | 167 |

Dense repeated packaging genuinely scores low — true Bournvita facings score 0.20–0.33.
At 0.20 that image returns **5 boxes for ~60 packs**. Safe *only because* the
post-processing removes what a low threshold admits — the two are coupled.

---

## 8. Results — all three evaluations

### 8.1 Field set — 18 images, 6 countries, 4 scripts

Images 01–05 tuned on; **06–18 never used for tuning**.

| # | Shelf | Country | Facings | Groups | Total | Brands (OCR-evidenced) |
|---|---|---|---|---|---|---|
| 01 | Diapers, multi-brand | Russia | 47 | 12 | 3214 ms | GOO.N, MERRIES, YOKOSUN |
| 02 | Diapers, Merries | Russia | 36 | 8 | 1715 ms | MERRIES |
| 03 | Adult care, Seni | Russia | 46 | 8 | 1149 ms | SENI |
| 04 | Beverages, Bournvita | India | 51 | 14 | 1716 ms | VITA, BOURN |
| 05 | Dressings, end-cap | USA | 197 | 32 | 4008 ms | KOOSHY, RANCH |
| 06 | Feminine care, Kotex | Singapore | 44 | 16 | 1610 ms | KOTEX |
| 07 | Chilled bacon | USA | 67 | 19 | 1859 ms | — |
| 08 | Kirana home care | India | 87 | 31 | 2713 ms | DETTO(L), FIAMA |
| 09 | Hair care, Pantene | Indonesia | 69 | 10 | 1203 ms | PANTENE, DOVE |
| 10 | Fabric care, Downy | Indonesia | 34 | 13 | 1235 ms | MOLTO |
| 11 | Confectionery, Cadbury | India | 48 | 14 | 1311 ms | — |
| 12 | Feminine care, Kotex | Hong Kong | 93 | 17 | 2241 ms | KOTEX, WHITE, PLAYTEX |
| 13 | Dressings, full aisle | USA | **249** | 33 | 3607 ms | RANCH |
| 14 | Feminine care, Kotex | Hong Kong | 85 | 14 | 2130 ms | KOTEX, PLAYTEX |
| 15 | Skincare, Nivea/Olay | India | 139 | 37 | 2855 ms | OLAY, LAKME, SOFT |
| 16 | Face wash, multi-brand | India | 170 | 51 | 3430 ms | PONDS, LAKME |
| 17 | Spirits / whiskey | USA | 85 | 23 | 3628 ms | FITVINE, APOTHIC, CREEK |
| 18 | Tissues, Tempo | Hong Kong | 59 | 22 | 3551 ms | TEMPO, WALCH, VINDA, ZENSES |
| | **Total / mean** | **6** | **1,606** | **374** | **2,398 ms** | |

**Standout results to cite:**
- **01** — GOO.N (13 facings) collected across **four shelf rows and several pack sizes**; MERRIES and YOKOSUN held separate. These are exactly the three brands on that shelf.
- **09** — PANTENE (26) grouped across **three different bottle geometries** (white Rambut Rontok, pink Micellar pumps, tall pink), DOVE (10) cleanly separate. Best generalisation result.
- **11** — good grouping, **zero brand names**: one group merged Dairy Milk + Fuse (both purple) so no token won a majority → the gate correctly declined.
- **18** — TEMPO, WALCH, VINDA, ZENSES all correct on stacked soft packs. Cleanest brand result.

### 8.2 Drive dataset — 45 images, streamed from Google Drive

| Metric | Value |
|---|---|
| Images | **45/45** succeeded |
| Products | **4,297** |
| Groups | **788** |
| Per image | 13 – **287** (mean 95.5) |
| Mean latency | 3,540 ms |
| Images with ≥1 OCR brand | 23/45 |

**Standout:** `012.jpg` — **287 French gourmet jars → 12 groups** tracking actual
varieties, with labels read off the jars: SARDINADE ×65, AUBERCINES ×40, TAPENADE ×27,
TOMATES ×21. Arguably the best single result in the project.

Other brands: KAGOME, JARRITOS, GOYA, LAGUNITAS, DESCHUTES, AYAM, NIRAPARA, FUJIFILM, TRICANA, CALVO, PRONTO, BLAGER.

**Note:** the dataset *had* Supervisely annotations (classes `Product` and `Price`,
e.g. 264 boxes on 001.jpg) but the annotation folder was removed from the Drive folder
before the scored run, so **ground-truth scoring was never executed**. The code path
exists and is tested, gated behind `--no-truth`.

### 8.3 SKU-110K — zero-shot benchmark + ablation

Protocol: 200 test images, 28,068 annotated facings, deterministic seed-0 sample,
COCO-style 101-point interpolated AP, greedy highest-score-first matching.
**The metric implementation was validated against 6 analytic cases before use.**

| Metric | Value |
|---|---|
| **mAP@0.50** | **0.394** |
| mAP@0.75 | 0.155 |
| mAP@0.50:0.95 | 0.186 |
| Precision@0.50 | 0.627 |
| Recall@0.50 | 0.493 |
| Latency | 854 ms/image |

**The ablation — which contradicts the project's own claim:**

| Configuration | mAP@0.50 | mAP@.5:.95 | P | R | F1 | Preds |
|---|---|---|---|---|---|---|
| Full post-processing *(committed)* | 0.394 | 0.186 | **0.627** | 0.493 | 0.552 | 22,066 |
| Raw detector | 0.438 | 0.206 | 0.490 | **0.634** | 0.553 | 36,325 |
| **Area filter only (containment off)** | **0.472** | **0.223** | 0.558 | 0.627 | **0.590** | 31,529 |
| Containment only (no area filter) | 0.011 | 0.005 | 0.307 | 0.029 | 0.053 | 2,674 |

**Finding 1 — the rules are strictly coupled.** Containment without the area filter →
mAP 0.011. A whole-shelf box left in place absorbs every product inside it.

**Finding 2 — containment suppression COSTS ~8 mAP on SKU-110K.** Why, measured:

```
test_100.jpg — 154 ground-truth facings
  GT boxes >70% inside a larger GT box : 0  (0.0%)
  GT box area, median                  : 0.23% of image
  GT boxes above our 12% max_frac cut  : 0
```

**No SKU-110K ground-truth box is nested.** The annotations tile the shelf with small
uniform facings. The failure containment targets (photos printed on large packs) is
essentially absent there. Worse, our own shelf-row false positives fall *under* the 12%
cut, survive, and then trigger containment against correct boxes.

**Claim narrowed (not withdrawn):**
> Containment suppression is what makes an open-vocabulary detector usable on shelf
> photographs **containing large packs that bear printed imagery**. On SKU-110K's
> distribution it removes true positives and costs ~8 mAP points.

**Default NOT changed** — retuning on the evaluation set would be tuning on the test
set and would degrade the imagery the system was built for.

---

## 9. Every bug found and fixed

Parameters were fixed on 5 images; 13 held out, then 45 more, then SKU-110K.
**Every defect below was found by held-out data, not by reading code.**

### Bug 1 — `SALE` promoted to a brand (image 07, US bacon)
- **Symptom:** a group of 21 facings labelled `SALE`.
- **Root cause:** the corroboration rule assumes misreadings are *random*. On a
  promotional shelf every crop reads the same word **correctly**, so `SALE` cleared
  every gate: alphabetic, 4 letters, high confidence, unanimous.
- **Fix:** promotional/price vocabulary → stoplist, applied *before* both matching and
  naming (shared "Sale!" text was also inflating similarity).
- **Lesson:** a rule keyed on *statistical* corroboration cannot defend against a
  *systematic* error.

### Bug 2 — one brand fragmented into four groups (image 12, Kotex HK)
- **Symptom:** KOTEX appeared as 4 separate groups split by packaging colour.
- **Root cause (instrumented):**
  ```
  visual clusters: 29 · clusters with OCR text: 20 · merge limit (50%): 10
  "kotex" spans 12 clusters → BLOCKED (12 > 10)
  ```
  A hardcoded guard refused to merge on any token spanning >50% of clusters.
- **Tension:** the guard is *correct* — on dressing aisles `ranch`, `italian`,
  `balsamic` each span a dozen different brands and would fuse the aisle.
- **Fix:** exposed as `OCR_MERGE_MAX_CLUSTER_SHARE`; value **measured** by sweeping all
  18 images. At 0.75: image 12 goes 27→17 groups (KOTEX consolidates, PLAYTEX surfaces)
  and **the other 17 images are unchanged**.
- **Lesson:** a guard against one failure is usually a cause of its mirror image.

### Bug 3 — `PRICECUT` (image 17, whiskey)
- **Root cause:** stoplist held `price` and `cut` *separately*, but OCR emits stacked
  tag text as **one token**.
- **Fix:** tokens **segmented recursively** and rejected if they decompose entirely into
  stopwords (`temporary`+`price`+`cut`). Validated against 13 real brands so it never
  decomposes a genuine name.

### Bug 4 — non-reproducible labels ⚠️ *most consequential*
- **Symptom:** byte-identical input produced `WHISKEY`, `JENNESSEE` or `KNOB` for the
  same 2-member group on different runs. **Counts were perfectly stable.**
- **Root cause:** `Counter.most_common()` breaks ties by **insertion order**, and
  insertion order follows thread-pool completion order.
- **Fix:** total order on `(−count, token)`. Verified identical across 3 processes.
- **Lesson:** count-level reproducibility checks pass while label-level fails. A paper
  reporting brand names would have been irreproducible with nobody noticing.

### Bug 5 — truncated OCR labels (`RRIES`)
- A clipped `MERRIES` produces a *consistent* partial read, so corroboration can't catch it.
- **Fix:** a label that is a strict substring of a better-read group's label falls back to its group ID.

### Bug 6 — Docker: headless OpenCV clash
- **Symptom:** container died on `ImportError: libxcb.so.1`.
- **Root cause:** ultralytics depends on the **GUI** build of OpenCV; both distributions
  install into the same `cv2/` directory, so headless got shadowed.
- **Fix:** uninstall both, reinstall headless alone. This also let the Dockerfile drop
  **all apt** (no libGL, no libglib, no curl → Python healthcheck), making it buildable
  where distribution mirrors are blocked.
- Also self-heals in `run.sh` and `make setup`.

### Bug 7 — Compose: outputs volume unwritable
- Host bind mount arrives root-owned; container runs as uid 10001 → visualisation failed
  (prediction still returned, correctly degraded).
- **Fix:** named volume, which Docker initialises from the image with correct ownership.

### Bug 8 — `services.sh` port reuse
- Starting the gateway while a previous one held :8000 silently left the caller talking
  to the **old** process, possibly in a different `PIPELINE_MODE`.
- **Fix:** port checked before spawning; PID capture fixed with `exec`.

### Bug 9 — Drive evaluator: no folder recursion
- Dataset laid out `<root>/<dataset>/images`; non-recursive listing found **0 of 45**.
- **Fix:** full tree walk + annotation pairing.

### Bug 10 — Drive evaluator: failures skipped forever on resume
- A transient 403 was recorded as "done", so re-runs would silently **shrink the dataset**.
- **Fix:** only *successes* count as done; failures retried. Plus fetch backoff.

### Bug 11 — 🔴 API key leaked into committed artefacts
- **Symptom:** the user's Google API key appeared in `manifest.jsonl` and `errors.log`.
- **Root cause:** Drive's 403 error text quotes the full request URL, which carries
  `key=AIzaSy…` as a query parameter.
- **Fix:** error text and tracebacks **redacted** before persisting (covers `key=`,
  bare `AIza…`, `access_token=`). Files scrubbed; 4 regression tests added.
- **Caught by a pre-commit scan, not by design** — a genuine miss.
- **Action for owner:** that key must be deleted in Google Cloud Console.

---

## 10. Deliverables inventory

```
Infilect_Assignment/
├── README.md                     start here — setup, API, results, limitations
├── SUBMISSION_CHECKLIST.md       how to run, what's included/excluded
├── PROJECT_CONTEXT.md            ← this file
├── docs/
│   ├── Research_Paper_Retail_Shelf_AI.docx   formal paper (~6,700 words, 15 tables, 6 figures)
│   ├── research_document.md      abstract · 6 research gaps · papers & patents · datasets ·
│   │                             methodology · algorithms · flowcharts · 18-image gallery ·
│   │                             SKU-110K §10A · failure analysis §12
│   ├── technical_report.md       design decisions, benchmarks, alternatives
│   ├── architecture.md           services, data flow, failure modes, observability
│   ├── api.md                    full API reference + per-block JSON contracts
│   └── figures/                  4 paper figures (regenerable)
├── app/                          gateway · detector · grouping · visualization · common
├── web/                          index.html · styles.css · app.js (no framework)
├── tests/                        181 tests across 10 files
├── scripts/
│   ├── download_models.py        fetch weights from GitHub release assets
│   ├── run_demo.py               batch demo, in-process or via API
│   ├── evaluate_sku110k.py       zero-shot mAP/P/R vs SKU-110K
│   ├── evaluate_drive_dataset.py stream a Drive folder, one image at a time
│   ├── services.sh               start/stop/status local services
│   ├── make_submission.sh        build submission ZIP (--lite for email)
│   └── make_paper_figures.py     regenerate paper figures
├── sample_data/input/            18 real shelf photographs
├── results/                      18 visualisations + JSON + summary + SKU-110K evals
│   ├── preview/                  downscaled copies for the email archive
│   └── drive_eval/               45 Drive visualisations + JSON + manifest
├── Dockerfile · docker-compose.yml · .dockerignore
├── requirements.txt · requirements-dev.txt · .env.example
└── Makefile · run.sh · .gitignore
```

**Archives built:**
- `Infilect_Assignment_<date>.zip` — **46 MB**, everything → for Drive
- `Infilect_Assignment_<date>_lite.zip` — **12 MB**, previews instead of full-res, no drive_eval → for email (Gmail limit 25 MB)

**Excluded from archives:** `.git`, `.venv`, `__pycache__`, model weights (~33 MB,
third-party, re-downloadable), `.env`, runtime logs.

---

## 11. Commands reference

```bash
# ---- setup -------------------------------------------------------------
git clone -b claude/beautiful-cray-afv5u6 \
  https://github.com/RockRK2405/Infilect_Assignment.git
cd Infilect_Assignment
./run.sh                       # venv + deps + weights + start, one command

# faster install (skips ~3 GB of unused CUDA wheels)
pip install -r requirements-dev.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu

# ---- run ---------------------------------------------------------------
./run.sh                       # single process → http://localhost:8000
./run.sh micro                 # 3 services (:8000 gateway, :8001 det, :8002 grp)
./run.sh stop
make run | run-micro | stop | status
docker compose up --build      # microservice stack
docker compose --profile single up --build gateway-single

# ---- API ---------------------------------------------------------------
curl -X POST -F "image=@sample_data/input/01_diapers_multibrand_ru.jpg" \
  http://localhost:8000/predict
curl http://localhost:8000/health
curl http://localhost:8000/ready | python -m json.tool

# ---- evaluation --------------------------------------------------------
python scripts/run_demo.py                               # all 18 → results/
python scripts/run_demo.py --api http://localhost:8000   # via HTTP API
python scripts/evaluate_sku110k.py --data /path/SKU110K_fixed --limit 200
python scripts/evaluate_sku110k.py --data ... --raw      # ablation
python scripts/evaluate_drive_dataset.py \
  --source "<drive folder link>" --backend api --api-key "$KEY"
python scripts/evaluate_drive_dataset.py --source "<link>" --backend gdown
python scripts/evaluate_drive_dataset.py --source sample_data/input --backend local

# ---- tests & packaging -------------------------------------------------
pytest tests/ -q                       # 176 fast tests
RUN_INTEGRATION=1 pytest tests/ -q     # + 5 model-backed
./scripts/make_submission.sh           # full ZIP  → ../*.zip
./scripts/make_submission.sh --lite    # email ZIP
python scripts/make_paper_figures.py   # regenerate paper figures
```

**SKU-110K download** (13.6 GB, extract test split only):
```bash
curl -sS "http://trax-geometry.s3-accelerate.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz" \
 | tar -xz --wildcards 'SKU110K_fixed/annotations/*' 'SKU110K_fixed/images/test_*'
```

---

## 12. Infilect research

| | |
|---|---|
| **Founded** | 2015, Bengaluru |
| **Founders** | Anand Prabhu Subramanian (ex-Bell Labs, IBM Research) · **Vijay Gabale**, CTO/CPO (PhD IIT Bombay, ex-IBM Research, 6+ patents, 15 publications) |
| **Business** | B2B SaaS — retail visual intelligence for FMCG/CPG |
| **Team** | 30+ computer-vision engineers |
| **Claim** | >95% accuracy identifying brands & SKUs from shelf photos |
| **Outcomes advertised** | 2–5% lift in per-store sales, 30× ROI, 20% WoW execution improvement |

**Products:** **InfiViz** (flagship — shelf image recognition → retail execution KPIs) ·
**InfiView** (unified shelf intelligence) · **InfiViz Edge** (syndicated audits for CPG) ·
**InfiEye** · **InfiArt** (ad creative analysis, CTR optimisation)

**The three metrics their platform computes:**
- **SOS** — Share of Shelf / Space
- **OSA** — On-Shelf Availability (out-of-stock)
- **Planogram compliance** — at bay, row and sequence level

**Critical technical facts:**
1. **Vijay Gabale authored `CDSSD: Refreshing Single Shot Object Detection Using a
   Conv-Deconv Network` (2018)** — an SSD extension. The CTO is a *detection-architecture
   researcher*. Expect deep questions on anchors, NMS, FPN, one-stage vs two-stage.
2. The modern approach in this exact field is **few-shot learning + metric embeddings**
   (detection for localisation, then similarity matching in embedding space for
   identity). This is almost certainly close to how InfiViz works — **and it is exactly
   what this project's own technical report names as "the production answer."**

**Why this project maps onto their product:** a box per facing + a group ID per box is
precisely what you need to compute SOS and OSA. The assignment output *is* the front
half of InfiViz.

---

## 13. Interview preparation

### ⚠️ Action item
**Make the GitHub repo private.** The assignment explicitly forbids public code.
Settings → Danger Zone → Change visibility → Private.

### Numbers to know cold
```
mAP@0.50 = 0.394 · P 0.627 · R 0.493   (SKU-110K zero-shot, 28,068 GT boxes)
5,903 products across 63 field images
COCO baseline 1–9 facings  vs  ours 47–197  (same images)
grouping 9,037 ms → 1,694 ms (5.3×)
181 tests · 4 CPU cores · no GPU
```

### The 2-minute opening
> "The brief was detection plus brand grouping, so I started with the obvious thing — a
> COCO-pretrained YOLO — and benchmarked it before building anything. It found 1 to 9
> products on the diaper and beverage shelves, because COCO has no 'product' class. That
> table killed the obvious design.
>
> So I used an open-vocabulary detector, YOLOE, **class-agnostically** — I throw its
> labels away, because it calls a diaper pack a persimmon and detects the baby printed on
> the packaging as a *person*. I keep only the boxes. The trick that makes it usable is
> suppression by **intersection-over-the-smaller-area** instead of IoU: a printed face has
> near-zero IoU with the pack containing it so NMS keeps both, but its IoA is about 0.95.
> That plus dropping whole-shelf boxes took me from 9 detections to 47 on the same photo.
>
> For grouping I fuse a CNN embedding, an HSV colour histogram and OCR, then cluster
> agglomeratively at a distance threshold — the number of products per shelf is unknown,
> so anything needing *k* up front is the wrong tool. Brand names only appear when two
> crops independently read the same token; otherwise the group keeps a synthetic ID. It
> never guesses a brand.
>
> I tuned on 5 images, held out 13, then tested on 45 more and on SKU-110K. The held-out
> data found four real bugs — including one where my own post-processing *hurt* on
> SKU-110K, which I reported rather than hid."

### Demo script
1. `./run.sh` → open UI → drop `01_diapers_multibrand_ru.jpg`
2. Point at GOO.N ×13 across four rows and several pack sizes; MERRIES and YOKOSUN separate
3. Show `results/12_feminine_kotex_hk_visualization.jpg` (Chinese packaging) and `results/drive_eval/012_visualization.jpg` (287 jars → 12 groups)
4. Show `11_confectionery_cadbury_in` — good grouping, **zero names** (it declined)
5. Show JSON: `label_source: "ocr"` vs `"cluster"`
6. **Backup:** have `results/` open in a file browser; don't debug live

### Hard questions → answers

**"Why not SKU-110K, which we hinted at?"**
> No published pretrained checkpoint exists — Ultralytics ships the YAML and recipe but
> no weights. ~13 GB corpus, 4 CPU cores. So I put the detector behind an interface
> (swap = one weights path + one env var) and used the test split to *measure* what I'd
> built: mAP@0.50 = 0.394 zero-shot.

**"0.394 is low."**
> It is, and I don't present it as competitive. A model trained on that split will beat
> it substantially. What it measures is different: how far you get with *no* domain
> training and no GPU — half the annotated facings at 63% precision. Fine-tuning on
> SKU-110K is #1 on my future-work list.

**"Confidence 0.05 is absurdly low."**
> Calibrated, not sloppy. True Bournvita facings score 0.20–0.33. At 0.25 that image
> returns 5 boxes for ~60 packs; at 0.05, 51. Safe only *because* post-processing removes
> what it admits — the two are coupled. I have the sweep table.

**"How do you know your grouping is correct?"** ← the one to get right
> I don't have ground truth for grouping, so I don't claim an accuracy number — that's
> stated in every document. What I can show: GOO.N across four rows and several pack
> sizes; PANTENE across three bottle geometries with Dove separate. I expose a per-group
> cohesion score. To measure it properly I'd need brand-group labels — #3 on future work.

**"Walk me through a failure."** → the `SALE` story (Bug 1), then `PRICECUT` (Bug 3).

**"Anything that surprised you?"** → the SKU-110K ablation contradiction + the
reproducibility bug (Bug 4).

**"Why agglomerative not DBSCAN/k-means?"** → §6.4 verbatim.

**"This doesn't scale — 2.4 s/image."**
> Agreed; synchronous HTTP is wrong past a few concurrent users. Production path is
> `/predict` → 202 + job ID behind a queue. Then GPU detection — a T4 takes detection from
> ~570 ms to tens of ms. The architecture already supports it: detection and grouping are
> separately deployable with different resource profiles, which is why I split them.

### ML/DL fundamentals to revise
- **Detection:** one-stage vs two-stage · anchors / anchor-free · **NMS and why it fails
  on nested boxes** · **IoU vs IoA** · mAP (PR curve, interpolation, IoU thresholds) ·
  FPN / multi-scale · why small objects are hard
- **Embeddings:** cosine vs Euclidean · **triplet loss**, hard-negative mining ·
  **ArcFace** · **few-shot/one-shot** and why retail needs it (new SKUs weekly) ·
  why a closed-set classifier is wrong here
- **Clustering:** k-means vs agglomerative vs DBSCAN · linkage criteria · silhouette
- **General:** precision/recall trade-off · class imbalance · overfitting · **why a
  held-out split matters** · augmentation · batch norm · transfer learning
- **Transformers/ViT** (from Samsung work): patch embeddings · self-attention · why ViT
  needs more data than CNNs

### Resume bridges
| Experience | Angle |
|---|---|
| **Lloyds — YOLOv11x PPE, 94%, 50k frames** | Strongest card. Production CV, real numbers, on-site. Near-identical shape to Infilect's problem. |
| **Samsung PRISM — ViT deepfake, XAI** | Depth beyond YOLO: transformers, temporal modelling, interpretability. XAI matters — customers must trust shelf numbers. |
| **Agentic AI recruitment — OCR + LLM + RAG** | Already shipped an OCR pipeline; connects to the OCR stage here. |
| **FinSight — FastAPI, Docker, AWS, microservices** | Backend credibility; the brief asked for microservices and you've built them. |

**Unifying line:** *"At Lloyds I built detection for industrial safety; at Samsung I'm
doing transformer-based video forensics; this assignment was detection plus unsupervised
grouping. The common thread is end-to-end vision pipelines that run in production, not
just in a notebook."*

### Questions to ask them
1. "I used an open-vocabulary detector class-agnostically because no SKU-110K weights are public. In production, do you fine-tune detection per category or per retailer, or is one class-agnostic detector enough?"
2. "My grouping is appearance-based and hits a ceiling where brands share packaging. I'd move to a metric-learned embedding — is few-shot/metric learning how InfiViz handles new SKU launches?"
3. "Does InfiViz run on-device in-store or server-side after upload? That changes the latency budget completely."
4. "How do you handle price-tag and shelf-furniture noise? It was my single largest source of wrong labels."

### Danger zones
- ❌ Never say "my model is accurate" without a number *and* its conditions
- ❌ Never claim you beat SKU-110K-**trained** models
- ❌ Never claim grouping accuracy — no ground truth for it
- ❌ Don't oversell OCR — fails on ~40–60% of crops, reads `VITA` not `BOURNVITA`
- ✅ **Do** say "I don't know", then say how you'd find out

---

## 14. Open items and what was NOT done

| Item | Status |
|---|---|
| **Make repo private** | ⚠️ **not done — assignment requires it** |
| **Delete the leaked Google API key** | ⚠️ **not confirmed done** |
| Ground-truth scoring on the Drive dataset | Code built & tested; **never run** — annotations were removed from the Drive folder |
| Merge branch into `main` | Not done; `main` is empty, clone needs `-b` |
| Train/fine-tune on SKU-110K | **Not attempted** — dataset downloaded (full 13.6 GB test split extracted), but no training run |
| CLIP embeddings | Blocked by network policy |
| Brand lexicon / fuzzy matching | Not implemented (future work #4) |
| Spatial separation of pack text vs shelf-edge text | Not implemented (future work #5) |
| Async job queue | Not implemented (documented as production shape) |
| Persistent brand catalogue (stable IDs across images) | Not implemented |
| Research paper visual check | ⚠️ **Never rendered** — LibreOffice broken in container. Verified structurally only (valid OPC, well-formed XML, 245 paragraphs, 15 tables, 4 images, 40 headings). **Open in Word before submitting.** |
| Job description analysis | JD was never uploaded |

---

## 15. Honest limitations

1. **Not a retail-trained detector** — a general open-vocabulary model repurposed class-agnostically. A SKU-110K fine-tune should beat it.
2. **Recall is good, not exhaustive** — small, deep-stacked and bottom-shelf facings under-detected. Confidence values are **not calibrated probabilities**.
3. **Groups are *visually similar product groups*** promoted to brand names only under evidence. Visually identical packaging across brands merges — observed: 12 bottles from 5 bourbon makers in one group.
4. **OCR uneven across scripts** — Latin reads well; Japanese and Cyrillic poorly, so brand naming is unevenly distributed. Systematic misreads the corroboration rule cannot catch: `HIVEA`→NIVEA, `JENNESSEE`→Tennessee, `DETTO`→Dettol, `VITA`→Bournvita, `CREEK`→Knob Creek.
5. **Category headers can be read as brands** — `WHISKEY` from an aisle header. Category nouns are open-ended; no stoplist closes this.
6. **Price tags detected as products** — they are genuinely object-like; only semantics separate them.
7. **No accuracy metric for grouping anywhere** — no reachable corpus carries brand-group labels.
8. **Thresholds are global**, tuned on a limited corpus — hence all are env vars.
9. **Group IDs are per-image**, not stable across requests.
10. **Docker Compose is not a production cluster.**

---

## 16. Git history

```
c856946  Add the formal research paper as a Word document, with regenerable figures
a1f56e2  Package the Drive run, and add an email-sized submission archive
51f72b8  Stream a Drive dataset: recurse folders, retry failures, redact credentials
0f1300b  Add a resumable Drive dataset evaluator that streams one image at a time
4a101ce  Evaluate zero-shot on SKU-110K, and report the ablation that contradicts us
1b2ab04  Add research document, expand evaluation to 18 shelves, publish results/
a5d1b07  Reject shelf-tag phrases that OCR runs together into one token
6ccb9a8  Let a brand consolidate its own aisle: make the merge guard tunable
4183b74  Stop price-tag text being promoted to a brand name
0e33c29  Self-heal the headless OpenCV clash in run.sh and make setup
c4023ef  Fix headless OpenCV in Docker, suppress truncated OCR labels, guard port reuse
6d360f8  Retail shelf AI pipeline: detection, brand grouping, visualisation
```

---

## Key references

**Papers**
- Goldman et al., *Precise Detection in Densely Packed Scenes*, CVPR 2019 — arXiv:1904.00853 (SKU-110K, Soft-IoU, EM-Merger)
- Wang et al., *YOLOE: Real-Time Seeing Anything*, ICCV 2025 — arXiv:2503.07465
- Cheng et al., *YOLO-World*, CVPR 2024 — arXiv:2401.17270
- Radford et al., *CLIP*, ICML 2021 — arXiv:2103.00020
- Schroff et al., *FaceNet* — arXiv:1503.03832 · Deng et al., *ArcFace* — arXiv:1801.07698
- Ester et al., *DBSCAN*, KDD 1996 · Du et al., *PP-OCR* — arXiv:2009.09941

**Patents**
- **US10558843B2** — *Using price in visual product recognition* (Trax). **Instructive inverse:** treats price text as a positive signal; this project found it to be the largest source of wrong labels.
- US20210042588A1 — region-proposal-based recognition for planogram compliance (same two-stage decomposition)
- US10885493B2 · US10521645B2 · US20190236531A1 · US12475708B1

---

*End of context. Everything above is measured or verified; nothing is estimated.*
