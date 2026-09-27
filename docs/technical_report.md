# Technical Report

**Retail shelf product detection and brand grouping**

---

## 1. Problem

Given a photograph of a retail shelf, produce for every product facing a
bounding box and a group id shared with other facings of the same
product/brand, returned as JSON with a colour-coded visualisation, through an
API designed for low latency and horizontal scale.

Retail shelf imagery is a specific and difficult regime:

- **Density.** 50–200 objects per image; our sample images run 36–197.
- **Repetition.** Neighbouring facings are often the *same* SKU, so the signal
  that separates "two facings of one product" from "two products" is subtle.
- **Occlusion and truncation.** Facings clip each other and the image border.
- **Photometry.** Store lighting, specular glare on plastic film, motion blur.
- **Scale variance.** A 1 L bottle and a sachet appear in the same frame.

Generic detectors trained on COCO-style photography are trained on almost the
opposite distribution: a handful of large, well-separated, distinct objects.

---

## 2. Requirements and how each is met

| # | Requirement (from the brief) | Where it is met |
| --- | --- | --- |
| 1 | Flask web server accepting images | `app/gateway/` — `POST /predict`, `multipart/form-data` |
| 2 | Detection model that works on retail shelves without heavy compute | YOLOE-11s prompt-free + retail post-processing; ~0.4–1.9 s/image on 4 CPU cores |
| 3 | Product grouping by brand, unique id per group | `app/grouping/` — fused visual + OCR similarity → `group_001`, `group_002`, … |
| 4 | Blocks buildable as microservices; scalable pipeline | Three Flask services; `PIPELINE_MODE=http` (§7) |
| 5 | No hardcoded paths for client-server communication | Multipart upload in, base64-in-body between services, URL out (§6) |
| 6 | Output visualisation images, colour-coded boxes | `app/visualization/renderer.py`; saved to `outputs/`, served by URL |
| 7 | JSON response with coordinates + group id per object | `docs/api.md`; every detection carries `bbox` and `group_id` |
| 8 | Minimum latency | Models loaded once, two-pass OCR, downscaling, batched embeddings (§8) |
| 9 | Setup and run instructions | `README.md`, `run.sh`, `Makefile`, `docker-compose.yml` |
| 10 | Input/output format for each block | `docs/api.md` §"Internal service contracts" |
| 11 | Write-up, alternatives, comparisons | This document (§10, §11) |
| 12 | Not published publicly | No remote configured; `.gitignore` excludes weights and artefacts |

---

## 3. Detection

### 3.1 What was tried

The brief suggests SKU-110K or similar. **No public pretrained SKU-110K
checkpoint exists.** Ultralytics ships the dataset YAML and training recipe but
no released weights, and the community repositories that train on it publish
code without release assets. Training one here was not viable: the dataset is
~13 GB and this is a 4-core CPU machine.

So three candidates were benchmarked on the actual sample shelves.

**Candidate A — YOLO11n, COCO weights, class-agnostic.**

| image | subject | detections |
| --- | --- | --- |
| 1.jpg | diaper packs | 9 |
| 2.jpg | diaper packs | 2 |
| 3.jpg | adult incontinence | 1 |
| 4.jpg | Bournvita | 1 |
| 5.jpg | salad dressings | 95 |

Unusable. COCO has no "product" or "packet" category, so the detector only
fires where a shelf item happens to resemble a COCO class. Image 5 scores well
only because dressing bottles *are* COCO `bottle`; the diaper shelves return
almost nothing. This is the decisive evidence against the obvious choice.

**Candidate B — classical proposals** (shelf-row detection via horizontal
projection, then vertical gradient segmentation). Rejected before
implementation: it is entirely hand-tuned, degrades badly on non-rectilinear
shelves and stacked or hanging product, and would have been the weakest part of
the system.

**Candidate C — YOLOE-11s, prompt-free, class-agnostic.** YOLOE is an
open-vocabulary detector; its prompt-free variant proposes objects from a
~4 500-class vocabulary with no text encoder and no prompt engineering. On the
same images it found 5–10× more true facings than COCO YOLO.

**Candidate C was selected.**

### 3.2 The class labels are discarded on purpose

YOLOE's labels on a shelf are noise: it calls a diaper pack `persimmon`, a
Bournvita pouch `coke`, and — because packaging carries photographs — it labels
the *printed baby's face* as `person`. None of that is retail information.

What YOLOE is genuinely good at is **objectness**: it localises the packs. So
the model is used purely as a class-agnostic region proposer. Every detection
is emitted as `class_name: "product"`, and product *identity* is expressed
entirely through `group_id`, which is what the assignment actually asks for.

### 3.3 Retail post-processing (the part that makes it work)

Raw YOLOE output is not usable as-is. Three filters, in
`app/detector/postprocess.py`, convert it into one box per facing.

**(a) Scene-box removal.** The detector emits one huge box for the shelf or the
whole aisle. Any box covering more than `DETECTION_MAX_BOX_FRAC` (default 12%)
of the image is dropped.

**(b) Containment suppression — the important one.** Standard NMS compares
boxes by IoU, and a baby's face printed on a diaper pack has a *tiny* IoU with
the pack that contains it, so NMS keeps both. The fix is to compare by
**intersection over the smaller box's area (IoA)**:

```
IoA(inner, outer) = area(inner ∩ outer) / area(inner)
```

A printed face scores IoA ≈ 0.95 against its pack while two adjacent packs
score ≈ 0. Boxes are visited largest-first and a box is dropped when its IoA
against an already-kept box exceeds `DETECTION_CONTAINMENT_IOA` (default 0.70),
so the outer product box survives and its printed contents do not.

**(c) Speck removal.** Boxes below `DETECTION_MIN_BOX_FRAC` (0.08% of the
image) are price tags, barcodes and shelf-edge artefacts.

Finally boxes are sorted into **shelf reading order** — grouped into rows by
vertical centre against the median box height, then left-to-right within a row
— so `det_001` is the top-left facing and ids are stable and human-checkable.

### 3.4 Confidence calibration

This mattered more than any other single parameter. YOLOE is not confident
about dense repeated packaging: on the Bournvita shelf, true facings score
0.20–0.33. Measured detection counts against the threshold:

| conf | 1.jpg | 2.jpg | 3.jpg | 4.jpg | 5.jpg |
| --- | --- | --- | --- | --- | --- |
| 0.20 | 30 | 23 | 28 | **5** | 147 |
| 0.12 | 38 | 29 | 32 | 27 | 176 |
| 0.08 | 45 | 34 | 39 | 45 | 194 |
| **0.05** | **47** | **36** | **46** | **51** | **197** |
| 0.03 | 45 | 38 | 46 | 64 | 167 |

The default confidence is therefore **0.05**, not the conventional 0.25. At
0.20 the Bournvita shelf returns 5 boxes for ~60 visible packs. At 0.03 recall
starts to fall again as false positives crowd NMS out. A low threshold is safe
here precisely *because* the post-processing above removes the junk that a low
threshold admits.

### 3.5 Honest limitations

- This is **not** a retail-trained detector. A SKU-110K or in-house fine-tune
  would beat it, particularly on small facings and heavy occlusion.
- Recall is good but not exhaustive; bottom shelves and deep-stacked product
  are under-detected.
- `confidence` values are low in absolute terms and should not be read as
  calibrated probabilities.
- The architecture anticipates this: swap `DETECTOR_WEIGHTS` to a fine-tune and
  nothing downstream changes.

---

## 4. Product grouping

Grouping is the substance of the assignment: *"groups products that fall under
the same brand … provide a unique id/label for each brand group."*

### 4.1 Signals

No single signal is sufficient, so three are fused.

**(a) CNN embedding** — 256-d penultimate-layer features from a YOLO11n
classification model pretrained on ImageNet-1k. Captures pack shape, layout and
texture.

*Problem discovered in practice:* ImageNet features for shelf crops occupy a
very narrow cone — raw cosine similarity between two unrelated packs is
routinely > 0.9, which makes any fixed threshold meaningless. *Fix:* the
embeddings are **mean-centred against the other crops in the same image** before
cosine similarity. Centring on the image's own distribution spreads the scores
across a usable range and makes a single global threshold work across images.

**(b) Colour histogram** — HS histogram in HSV, plus a value histogram,
square-rooted so a dot product behaves like a Bhattacharyya coefficient. The
crop centre is weighted over the border, because box edges usually include a
sliver of the neighbouring pack.

Packaging colour is a genuinely strong brand signal — GOO.N blue, Bournvita
orange, Merries white/pink — and unlike the CNN it stays reliable on small,
blurred crops. It carries a near-equal weight (0.45 vs 0.55) for that reason.

**(c) OCR text** — the only signal that provides *evidence for an actual brand
name*. Everything else measures "these look alike"; OCR can show that two packs
both say `GOO.N`.

Engine: **RapidOCR** (PP-OCR models on ONNX Runtime). Chosen because the models
ship inside the pip wheel, so OCR works fully offline with no model download —
and because it runs on CPU in ~130 ms per crop after tuning. It is strictly
optional: if it is missing or fails, the pipeline logs it once and groups
visually.

### 4.2 Fusion, and why OCR is positive-only

Visual signals are a weighted mean. OCR is then folded in **asymmetrically**:

```
fused = visual + w_ocr · text_similarity · (1 − visual)
```

Shared brand text pulls a pair toward 1.0; *absent* text does nothing. OCR
fails silently and often — glare, angled packs, small facings, non-Latin
scripts — so an unreadable crop must not be evidence that two packs differ.
A false split is worse than a missed merge here: a split scatters one brand
across several groups, while a missed merge leaves a group that is still
internally correct.

### 4.3 Clustering

**Agglomerative clustering, average linkage, on `1 − similarity`, with a
distance threshold** (`GROUPING_THRESHOLD`, default 0.72).

The number of distinct products on a shelf is unknown and varies per image, so
any algorithm requiring `k` up front (k-means, spectral) is the wrong tool. A
distance cutoff discovers the group count from the data. Average linkage over
single linkage avoids chaining, where a run of slightly-similar packs merges
two genuinely different brands. A dependency-free union-find fallback is
included in case scikit-learn is unavailable.

### 4.4 Two-pass design (latency and quality together)

The first implementation OCR'd every crop. On the 47-facing diaper shelf that
cost **9.0 s**, of which 6.3 s was OCR — embeddings were only 97 ms.

The pipeline was restructured into two passes:

1. **Visual clustering** on CNN + colour. Cheap (~100 ms).
2. **OCR on a sample of each cluster** (`OCR_SAMPLES_PER_GROUP`, default 3),
   then use shared brand text to **merge** clusters the visual features split.

This bounds OCR cost by the number of *groups* rather than the number of
*facings*, which is what makes the stage scale on dense shelves. Combined with
engine tuning (`det_limit_side_len=320`, angle classifier off: 257 ms → 129 ms
per crop, identical text) and a pool of single-threaded readers across cores,
grouping went **9037 ms → 1694 ms on the same image, with better output**.

The merge step is also a quality win, not just a speed one: the same brand in
two pack sizes often lands in two visual clusters, and shared text pulls them
back together. Merge tokens must be ≥ 4 characters and must not appear across
more than half the clusters, so a generic word cannot fuse the whole shelf.

### 4.5 Group ids and labels

Groups are ordered largest-first (ties broken by first appearance on the shelf,
so ids are reproducible) and numbered `group_001`, `group_002`, …

Naming is where it would be easy to cheat, so the rules are strict. A group is
labelled with a brand name **only** when all of the following hold:

1. At least **two different crops** in the group independently read the same
   token. One reading is never enough.
2. That token is the majority reading among crops that were legible.
3. Mean OCR confidence ≥ `OCR_LABEL_MIN_CONF` (0.80) — stricter than the 0.55
   used for similarity.
4. The token is **brand-like**: alphabetic (dots and ampersands allowed, so
   `GOO.N` passes), ≥ 4 letters. This rejects pack codes like `M58`, `XL24`,
   `L54`, `92C`, which are useful for *matching* but must never name a group.

Otherwise the group keeps its `group_00N` id. The response always reports
`label_source` as `"ocr"` or `"cluster"`, so a consumer can tell a
text-evidenced brand from a synthetic id.

The corroboration rule was added after observing exactly the failure it
prevents: single high-confidence misreads produced labels like `RRIES` (clipped
MERRIES), `KAOCDEL`, `RAISAMK`. Requiring two independent readings removed
every one of them while keeping the real brands.

**The system never guesses a brand.** Where evidence is absent, the output is a
group id — which is what the assignment asks for.

### 4.6 Measured behaviour

| image | facings | groups | brands named by OCR |
| --- | --- | --- | --- |
| 1.jpg | 47 | 12 | GOO.N (13), MERRIES (5), YOKOSUN (5) |
| 2.jpg | 36 | 8 | MERRIES |
| 3.jpg | 46 | 8 | SENI |
| 4.jpg | 51 | 14 | VITA (19) — *Bournvita* |
| 5.jpg | 197 | 32 | KOOSHY, RANCH |

On image 1 the three named groups are the three real brands on that shelf, and
GOO.N is correctly collected across four different shelf rows and several pack
sizes.

### 4.7 What broke on unseen shelves

The pipeline was tuned on five images and then run unchanged on eight more from
five countries. Two real defects surfaced that the original set could not have
exposed.

**Price-tag text promoted to a brand.** A US bacon aisle returned a group of 21
facings labelled `SALE`. The boxes were right; the name came from the yellow
"Sale!" tags sitting inside the crops. The corroboration rule could not catch
it, because that rule assumes a misreading is random -- here every crop read
the same word *correctly*, so `SALE` cleared every bar: alphabetic, four
letters, high confidence, unanimous. Fixed upstream of naming: promotional and
price vocabulary now joins the stoplist, so those tokens are dropped before
either matching or naming sees them. Shared "Sale!" text was also inflating
similarity between unrelated packs.

**Shelf tags survive concatenation.** A US whiskey aisle returned a group
labelled `PRICECUT`, from the green "Price Cut" tags. The stoplist already held
`price` and `cut` separately, but OCR emits tag phrases as a single token when
the words are set tight or stacked on two lines. Enumerating every
concatenation is hopeless, so a token is now *segmented* instead: if it splits
end to end into stopwords (`temporary` + `price` + `cut`), it is dropped. The
segmenter is bounded to three parts and was checked against thirteen real
brands -- `bournville`, `johnsonville`, `smithfield`, `fitvine` -- to confirm it
never decomposes a genuine name.

**A single-brand aisle defeats the merge guard.** A Hong Kong sanitary-pad bay
returned Kotex as *four* groups, split by packaging colour. The text-merge step
should have consolidated them, and the diagnostic showed exactly why it did
not: `kotex` spanned 12 of the 20 text-bearing clusters, over the guard that
refuses to merge on a token spanning more than half of them.

That guard is not wrong. On the dressing aisles, `ranch`, `italian` and
`balsamic` each span a dozen *different* brands, and merging on them would fuse
the aisle into one group. The guard protects against exactly that. But its cost
is the mirror case: on a bay stocked by one brand, the real brand legitimately
appears everywhere and is refused.

Rather than pick a side, the share became a setting
(`OCR_MERGE_MAX_CLUSTER_SHARE`) and the value was chosen by sweeping all 13
unique images. At 0.75 the Kotex bay consolidates (27 groups -> 17, with
PLAYTEX also surfacing) and the other twelve images are unchanged in both group
count and brand names. That is the default.

### 4.8 Honest limitations

- Grouping is **visual-similarity-first**. Two brands with similar packaging
  can merge; one brand with a redesigned variant can split.
- The CNN is ImageNet-pretrained, not trained on packaging. A model trained
  with a metric-learning objective on retail crops would be substantially
  better (§11).
- OCR reads Latin script well and Japanese/Cyrillic packaging poorly, so brand
  naming is uneven across the sample set.
- `VITA` rather than `BOURNVITA` is an artefact of word-level OCR segmentation.
  It is the token actually read, and the system reports what it read.
- The threshold is global. Per-image adaptive thresholding would likely help.

---

## 5. Visualisation

Requirements: boxes drawn, colour-coded by group, group id shown, output saved
to a file, displayable in a browser.

**Colours are generated, not enumerated.** Hues are walked by the golden-ratio
conjugate (0.618…), which spreads any number of groups evenly around the wheel:

```python
hue = (index * 0.618033988749895) % 1.0
```

There is no fixed palette and therefore no cap on group count — image 5 renders
32 distinct groups. Saturation and value alternate between groups so adjacent
colours differ in more than hue alone, which helps with colour-vision
deficiency. A hash-based fallback keeps a group's colour stable when rendered
in isolation.

Each box carries a chip showing `G<n>` (or the brand name) and the confidence,
drawn on a filled background with black or white text chosen by the chip's
luminance so it stays readable over busy packaging. Labels flip below the box
when there is no room above. A translucent legend lists the largest groups with
their member counts.

Line and font sizes scale with image dimensions, so a 900 px and a 4000 px
image produce visually comparable output. The input image is never mutated; the
renderer works on a copy.

---

## 6. No hardcoded paths

| Hop | Mechanism |
| --- | --- |
| Client → gateway | `multipart/form-data` bytes; the server never opens a client path |
| Gateway → detector/grouping | base64 JPEG inside the JSON body; no shared volume |
| Gateway → client | `/outputs/<request_id>.jpg`, a route this app serves |

Output filenames derive from a **server-generated UUID**, never from the
uploaded filename. The `/outputs/<id>` route pattern-checks the id and verifies
the resolved path stays inside the output directory; traversal attempts return
404. This is covered by tests in `tests/test_api.py`.

---

## 7. Scalability

### Implemented

- **Stateless gateway.** No session or local state in the request path, so
  instances sit behind a load balancer without affinity.
- **Independently deployable blocks.** `PIPELINE_MODE=http` splits detection
  and grouping into their own services, each with its own health check, its own
  resource profile and its own scaling knob. `docker compose up --scale
  detector=3` gives three detector replicas; Compose's internal DNS
  round-robins and the gateway needs no change.
- **Per-block tuning.** The detector is compute-bound and wants CPU/GPU; the
  grouping service is OCR-bound and wants thread parallelism. They are
  configured separately (`OCR_WORKERS`, `DEVICE`, worker counts).
- **Connection pooling** between services; **bounded work** per request
  (`DETECTION_MAX_DET`, `OCR_MAX_CROPS`, `MAX_IMAGE_DIM`) so one pathological
  image cannot monopolise a worker.
- **Bounded output storage** (`OUTPUT_RETENTION`).

### Proposed, not implemented

To be explicit: **Docker Compose is not a production cluster.** It runs
containers on one host with no autoscaling, no rolling deploys, no failover.
For real traffic:

- **Async job queue** (Celery/RQ + Redis, or SQS) with `POST /predict`
  returning `202` and a job id. At ~2–3 s per image, synchronous HTTP is the
  wrong shape above a handful of concurrent users.
- **Kubernetes** with an HPA on queue depth, and a GPU node pool for detector
  pods. A T4 would cut detection from ~700 ms to ~30 ms.
- **Dedicated model serving** (Triton/TorchServe) with dynamic batching, which
  matters most for the embedding model.
- **Object storage** (S3/GCS) for visualisations with presigned URLs, replacing
  the local `outputs/` directory.
- **Caching** on a perceptual hash of the image for repeated shelf audits.
- **Metrics** — Prometheus histograms per stage; the `Timings` object already
  collects exactly the right numbers.

---

## 8. Performance

Measured on 4 CPU cores, no GPU, `PIPELINE_MODE=inproc`, images downscaled to a
1600 px long side.

| image | facings | groups | detection | grouping | visualise | **total** |
| --- | --- | --- | --- | --- | --- | --- |
| 1.jpg | 47 | 12 | 1059 ms | 2626 ms | 41 ms | **3774 ms** |
| 2.jpg | 36 | 8 | 713 ms | 1106 ms | 11 ms | **1860 ms** |
| 3.jpg | 46 | 8 | 362 ms | 786 ms | 11 ms | **1183 ms** |
| 4.jpg | 51 | 14 | 394 ms | 1394 ms | 12 ms | **1824 ms** |
| 5.jpg | 197 | 32 | 1028 ms | 3341 ms | 18 ms | **4396 ms** |

Mean end-to-end: **2607 ms**. Model load (~3.6 s for all three) happens once at
startup and is not in the request path.

### What was optimised, with evidence

| Change | Before | After |
| --- | --- | --- |
| OCR every crop → OCR group representatives | 9037 ms | 3451 ms |
| RapidOCR `det_limit_side_len=320`, angle classifier off | 257 ms/crop | 129 ms/crop |
| Pool of single-threaded readers, one per core | 3451 ms | 1694 ms |
| **Grouping stage overall** | **9037 ms** | **1694 ms** |

Other measures: models loaded once per process; embeddings computed in batches
(32 crops ≈ 90 ms); images downscaled once and reused by both blocks; OCR crops
capped at 384 px; visualisation drawn on a single copied array; pooled HTTP
connections in `http` mode.

`http` mode adds ~150–300 ms per request for base64 encoding and two round
trips — the measured cost of the microservice topology.

### Where the remaining time goes

Grouping still dominates, and within it OCR. Turning OCR off
(`OCR_ENABLED=false`) drops grouping to roughly 150–300 ms, at the cost of
brand names. The next real win is a GPU for detection and a batched embedding
server, not further CPU micro-tuning.

---

## 9. Reliability

Failure modes and responses are tabulated in `docs/architecture.md` §8. The
principle: **degrade rather than fail.** OCR missing → group visually.
Embedding model missing → group on colour. Visualisation fails → still return
the JSON. Zero detections → `200 OK` with empty arrays, because an empty shelf
is a valid answer.

Errors return a stable machine-readable `code` and a safe message; stack traces
are logged server-side and never sent to a client (unless `DEBUG_ERRORS=true`,
which is documented as local-only). Uploads are validated by magic bytes rather
than extension. Every response carries a request id that correlates logs across
all three services.

---

## 10. Alternatives considered

### Detector

| Option | Verdict |
| --- | --- |
| **YOLO11n/s, COCO weights** | **Benchmarked and rejected** — 1–9 detections on diaper shelves (§3.1). COCO has no product category. |
| **YOLOE-11s prompt-free, class-agnostic** | **Chosen.** 5–10× the recall, CPU-viable, weights on a public GitHub release. |
| YOLO-World with text prompts | Plausible, needs a CLIP text encoder (unavailable in this environment) and prompt tuning. Worth revisiting. |
| SKU-110K fine-tune | **The right answer for production**, and what the brief hints at. No public checkpoint exists; the ~13 GB dataset and CPU-only hardware made training infeasible here. |
| Faster R-CNN / DETR / RT-DETR | Higher accuracy on dense scenes, several seconds per image on CPU. Fails the "without a lot of compute" requirement. |
| Classical CV proposals | Rejected — hand-tuned and brittle on non-rectilinear shelves. |

### Grouping

| Option | Verdict |
| --- | --- |
| **Fused CNN + colour + OCR, agglomerative** | **Chosen.** Complementary signals; no `k` needed; OCR supplies real brand evidence. |
| Colour histograms only | Fast and surprisingly strong, but merges different brands sharing a palette. Retained as the degraded fallback. |
| CLIP embeddings | Likely the single biggest quality win — CLIP separates packaging far better than ImageNet features and its text tower could match crops to brand names directly. Not available here (blocked model host), hence the ImageNet CNN. |
| SIFT/ORB keypoint matching | Excellent for exact same-SKU matching, O(n²) descriptor matching and weak across pack sizes. |
| Metric learning on retail crops | The production answer: train with triplet/ArcFace loss on labelled SKU crops. Needs labelled data. |
| k-means | Rejected — requires `k`, which is exactly what is unknown. |
| DBSCAN | Reasonable alternative; `eps` proved harder to set stably across images than an average-linkage cutoff. |
| OCR-only grouping | Rejected — OCR fails on 40–60% of crops in this sample set; visual features must carry the baseline. |

### Architecture

| Option | Verdict |
| --- | --- |
| **Microservices + in-process mode behind one interface** | **Chosen.** Demonstrates the required topology while keeping the low-latency path; the tradeoff is measurable. |
| Monolith only | Lowest latency, but fails the "blocks as microservices / scalable" requirement and forces the detector and grouper to scale together. |
| Microservices only | Satisfies the brief but adds ~150–300 ms and three processes to run a demo. |
| Async queue + workers | The right production shape (§7); too much moving infrastructure for a runnable demo. |
| gRPC between services | Faster than JSON+base64 and worth it in production; costs schema tooling and makes the blocks harder to exercise with `curl`. |

---

## 11. Limitations, stated plainly

1. **The detector is not retail-trained.** It is a general open-vocabulary
   model repurposed class-agnostically with retail-specific post-processing.
   A SKU-110K fine-tune would beat it.
2. **Detection recall is good, not exhaustive.** Small, deep-stacked and
   bottom-shelf facings are under-detected. Confidence values are low in
   absolute terms and are not calibrated probabilities.
3. **Brand grouping is not guaranteed.** Groups are *visually similar product
   groups*, promoted to brand names only where OCR corroborates. Similar
   packaging across brands can merge; a redesigned variant can split.
4. **OCR depends on image quality and script.** Latin packaging reads well;
   Japanese and Cyrillic packaging in the sample set reads poorly, so brand
   naming is uneven. `VITA` rather than `BOURNVITA` is a word-segmentation
   artefact.
5. **Brand names still carry OCR noise.** Across eighteen shelves the
   remaining bad labels are all misreadings rather than logic errors: `HIVEA`
   for NIVEA, `JENNESSEE` for Tennessee, `DETTO` for Dettol, `VITA` for
   Bournvita. The corroboration rule cannot catch these because the misreading
   is *systematic* -- the same glyph confusion or the same crop truncation
   happens on every facing, so two independent reads agree on the same wrong
   answer. Fuzzy matching against a brand lexicon would fix most of them.
6. **Category and aisle headers can be mistaken for brands.** A "Whiskey"
   shelf header sits inside the crops beneath it. Unlike promotional words,
   category nouns are an open-ended set, so no stoplist closes this properly;
   a brand lexicon or a check that the text sits on the pack rather than the
   shelf edge is the real fix.
7. **Visually identical packaging across brands still merges.** On the whiskey
   aisle, twelve bottles from five different bourbon makers landed in one
   group: brown glass, dark liquid, similar label geometry. This is the
   fundamental ceiling of appearance-based grouping and is what a
   metric-learning embedding trained on retail crops would address.
8. **No quantitative accuracy numbers.** The sample images have no ground-truth
   boxes or group labels, so every figure here is a count or a latency, never a
   precision/recall claim. Reporting mAP without annotations would be
   fabrication.
9. **Single-host demo.** Docker Compose is not a cluster (§7).
10. **Thresholds are global,** tuned on five images. A different retail category
   may need different values; they are all environment variables for that
   reason.
11. **Grouping is per-image.** Group ids are not stable across requests; the
   same brand is `group_001` in one image and `group_003` in another. A
   persistent catalogue with stable brand ids would be the production design.

### What I would do next, in priority order

1. Fine-tune a small YOLO on SKU-110K — the largest single accuracy win.
2. Replace the ImageNet CNN with CLIP, or with an embedding trained on retail
   crops using a metric-learning objective.
3. Label a validation set and report real precision/recall/mAP and grouping
   purity (e.g. adjusted Rand index) instead of counts.
4. Move detection to GPU and batch the embedding model behind a model server.
5. Make `POST /predict` asynchronous behind a queue.
6. Add a persistent brand catalogue so group ids are stable across images.

---

## 12. Summary

The pipeline detects products on retail shelves and groups them by
brand/product with colour-coded visualisations, over a Flask API that runs
either as a single low-latency process or as three independently scalable
microservices. On the five sample shelves it finds 36–197 facings per image and
resolves them into 8–32 groups at ~2.7 s mean end-to-end on 4 CPU cores, naming
real brands — GOO.N, MERRIES, YOKOSUN, SENI, KOOSHY — only where OCR evidence
supports the name.

The two decisions that mattered most were empirical, not architectural:
benchmarking the obvious COCO detector and discarding it on the evidence, and
discovering that IoA-based containment suppression is what turns a noisy
open-vocabulary detector into a usable product detector. The two that mattered
most for latency were restructuring OCR into a two-pass design and tuning the
OCR engine — together a 5.3× speedup on the grouping stage.

Where the system does not know something — a brand name it cannot read, an
accuracy figure it cannot measure — it says so.
