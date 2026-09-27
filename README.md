# Retail Shelf AI Pipeline

Detects every product facing on a retail shelf photograph, groups the facings
that belong to the same brand/product, and returns coordinates plus a group id
for each object as JSON — with a colour-coded visualisation.

Built as a Flask API with the detection and grouping blocks as independently
deployable microservices.

```
POST /predict  (shelf photo)
   ↓
47 products  ·  12 groups  ·  3.3 s on 4 CPU cores
   ↓
JSON: bbox + group_id per product  +  /outputs/<id>.jpg
```

---

## Table of contents

1. [What it does](#1-what-it-does) · 2. [Results](#2-results-on-the-sample-images) ·
3. [Architecture](#3-architecture) · 4. [Models](#4-models-and-why-they-were-chosen) ·
5. [Install](#5-installation) · 6. [Run locally](#6-running-locally) ·
7. [Run with Docker](#7-running-with-docker) · 8. [API](#8-api) ·
9. [Web UI](#9-web-ui) · 10. [Demo script](#10-batch-demo-script) ·
11. [Tests](#11-tests) · 12. [Performance](#12-performance) ·
13. [Configuration](#13-configuration) · 14. [Limitations](#14-limitations) ·
15. [Scaling](#15-scalability) · 16. [Troubleshooting](#16-troubleshooting) ·
17. [Project layout](#17-project-layout)

---

## 1. What it does

| Stage | What happens |
| --- | --- |
| **Upload** | Image arrives as `multipart/form-data`. Validated by size, extension **and magic bytes**. |
| **Detection** | An open-vocabulary YOLO model proposes objects; retail post-processing turns that into one box per product facing. |
| **Grouping** | Each box is cropped, embedded (CNN + colour histogram), optionally OCR'd, then clustered. Every detection gets a `group_id`. |
| **Visualisation** | Boxes drawn, one colour per group, labelled, saved and served by URL. |
| **Response** | JSON with per-object coordinates, group ids, per-stage timings and a visualisation URL. |

### Assignment requirements

| Requirement | Status |
| --- | --- |
| Flask server accepting images | ✅ `POST /predict`, web UI at `/` |
| Detection model for retail shelves, low compute | ✅ YOLOE-11s class-agnostic + retail post-processing, ~0.4–1.9 s on CPU |
| Product grouping by brand, unique id per group | ✅ Fused visual + OCR similarity → `group_001`, `group_002`, … |
| Blocks as microservices, scalable pipeline | ✅ 3 Flask services, `PIPELINE_MODE=http`, independently scalable |
| No hardcoded paths for client-server comms | ✅ Upload in, base64-in-body between services, URL out |
| Output visualisation images, colour-coded | ✅ `results/`, served at `/outputs/<id>` |
| JSON with coordinates + group id per object | ✅ [`docs/api.md`](docs/api.md) |
| Minimum latency | ✅ Models loaded once; grouping optimised 9037 ms → 1694 ms |
| Setup/run instructions | ✅ This file, `run.sh`, `Makefile`, `docker-compose.yml` |
| Input/output format per block | ✅ [`docs/api.md`](docs/api.md#internal-service-contracts) |
| Write-up with alternatives | ✅ [`docs/technical_report.md`](docs/technical_report.md) |
| Not published publicly | ✅ No git remote; weights and artefacts gitignored |

---

## 2. Results

**18 real shelf photographs, 6 countries, 4 scripts, 4 CPU cores, no GPU.**
Images 01–05 were used to tune parameters; **06–18 were never used for tuning**
and were run with parameters frozen.

| # | Shelf | Country | Facings | Groups | Total | Brands named by OCR |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | Diapers, multi-brand | Russia | 47 | 12 | 3214 ms | GOO.N, MERRIES, YOKOSUN |
| 02 | Diapers, Merries | Russia | 36 | 8 | 1715 ms | MERRIES |
| 03 | Adult care, Seni | Russia | 46 | 8 | 1149 ms | SENI |
| 04 | Beverages, Bournvita | India | 51 | 14 | 1716 ms | VITA, BOURN |
| 05 | Dressings, end-cap | USA | 197 | 32 | 4008 ms | KOOSHY, RANCH |
| 06 | Feminine care, Kotex | Singapore | 44 | 16 | 1610 ms | KOTEX |
| 07 | Chilled bacon | USA | 67 | 19 | 1859 ms | — |
| 08 | Kirana home care | India | 87 | 31 | 2713 ms | DETTOL, FIAMA |
| 09 | Hair care, Pantene | Indonesia | 69 | 10 | 1203 ms | PANTENE, DOVE |
| 10 | Fabric care, Downy | Indonesia | 34 | 13 | 1235 ms | MOLTO |
| 11 | Confectionery, Cadbury | India | 48 | 14 | 1311 ms | — |
| 12 | Feminine care, Kotex | Hong Kong | 93 | 17 | 2241 ms | KOTEX, WHITE, PLAYTEX |
| 13 | Dressings, full aisle | USA | **249** | 33 | 3607 ms | RANCH |
| 14 | Feminine care, Kotex | Hong Kong | 85 | 14 | 2130 ms | KOTEX, PLAYTEX |
| 15 | Skincare, Nivea/Olay | India | 139 | 37 | 2855 ms | OLAY, LAKME |
| 16 | Face wash, multi-brand | India | 170 | 51 | 3430 ms | PONDS, LAKME |
| 17 | Spirits / whiskey | USA | 85 | 23 | 3628 ms | FITVINE, APOTHIC |
| 18 | Tissues, Tempo | Hong Kong | 59 | 22 | 3551 ms | TEMPO, WALCH, VINDA, ZENSES |
| | **Total / mean** | **6** | **1606** | **374** | **2398 ms** | |

Every annotated image and its full JSON is committed in
**[`results/`](results/)**.

### Measured accuracy — zero-shot on SKU-110K

The 18 shelves above have no ground truth, so no accuracy metric is computed on
them. Accuracy is instead measured against **SKU-110K** — the canonical
densely-packed retail benchmark — which the detector has **never been trained
on**:

| Metric | Value |
| --- | --- |
| mAP@0.50 | **0.394** |
| mAP@0.50:0.95 | 0.186 |
| Precision@0.50 | 0.627 |
| Recall@0.50 | 0.493 |
| Sample | 200 test images, **28,068 annotated facings** |

An ablation on that benchmark **contradicted one of this project's own claims**:
containment suppression, presented as the load-bearing post-processing rule,
*costs* ~8 mAP points on SKU-110K, because its annotations contain no nested
boxes for the rule to remove. The finding is reported in full rather than
omitted, and the claim narrowed —
[`docs/research_document.md`](docs/research_document.md) §10A.

```bash
python scripts/evaluate_sku110k.py --data /path/to/SKU110K_fixed --limit 200
```

### Two examples

**Grouping across shelf rows and pack sizes** — GOO.N (13 facings) collected
across four rows and several pack sizes, MERRIES and YOKOSUN held separate:

![Diaper shelf](results/01_diapers_multibrand_ru_visualization.jpg)

**Generalisation to unseen packaging** — PANTENE (26) grouped across three
different bottle geometries while DOVE (10) stays separate:

![Pantene shelf](results/09_haircare_pantene_id_visualization.jpg)

**Testing on held-out shelves exposed four real defects** the tuning set could
not have revealed — a promotional word promoted to a brand name, a merge guard
that inverts on single-brand aisles, concatenated shelf-tag text, and a
tie-break that made labels irreproducible. All four are diagnosed to root cause
and fixed; see [`docs/research_document.md`](docs/research_document.md) §12.

> **Brand names are evidence-backed, never guessed.** A group is only named
> when two or more crops independently read the same brand-like token at ≥ 0.80
> OCR confidence. Otherwise it keeps its `group_00N` id, and `label_source` in
> the response says which you got.

---

## 3. Architecture

```
          Browser / API client
                   │ multipart/form-data
                   ▼
     ┌─────────────────────────────┐
     │   FLASK API GATEWAY  :8000  │   validation · orchestration
     │   / · /predict · /health    │   box rescaling · response
     │   /ready · /outputs/<id>    │
     └──────┬───────────────┬──────┘
            │ image_b64     │ image_b64 + detections
            ▼               ▼
   ┌────────────────┐  ┌──────────────────┐
   │ DETECTION:8001 │─▶│  GROUPING :8002  │
   │ YOLOE + retail │  │ CNN + colour     │
   │ post-processing│  │ + OCR → clusters │
   └────────────────┘  └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │  VISUALISATION   │  colour per group
                       └──────────────────┘
```

**Two topologies, one codebase.** `PIPELINE_MODE` chooses how the gateway
reaches the blocks:

| | `inproc` (default) | `http` |
| --- | --- | --- |
| Processes | 1 | 3 |
| Latency overhead | – | ~150–300 ms |
| Scaling | replicate whole app | scale each block independently |
| Use for | demo, lowest latency | production, GPU detector workers |

The assignment asks for both minimum latency *and* microservices, and those
pull against each other. Rather than pick one, the boundary is an interface
with two implementations, so the tradeoff is measurable. Details in
[`docs/architecture.md`](docs/architecture.md).

---

## 4. Models, and why they were chosen

| Role | Model | Source | Size |
| --- | --- | --- | --- |
| Detection | **YOLOE-11s prompt-free**, used class-agnostically | [ultralytics/assets releases](https://github.com/ultralytics/assets/releases) | 27 MB |
| Embedding | **YOLO11n-cls**, ImageNet-1k pretrained | same | 5.5 MB |
| OCR | **RapidOCR** (PP-OCR on ONNX Runtime) | bundled inside the pip wheel | ~15 MB |

Both `.pt` files are fetched by `scripts/download_models.py` from public
Ultralytics GitHub release assets. Nothing is paid, private or committed to the
repository. RapidOCR ships its models inside the wheel, so OCR works **fully
offline** with no runtime download.

### Why not a plain COCO YOLO?

It was tried first and **benchmarked as unusable** on these images:

| conf 0.15 | 1.jpg | 2.jpg | 3.jpg | 4.jpg | 5.jpg |
| --- | --- | --- | --- | --- | --- |
| YOLO11n (COCO) | 9 | 2 | 1 | 1 | 95 |
| **YOLOE (chosen)** | **47** | **36** | **46** | **51** | **197** |

COCO has no "product" category, so a COCO detector only fires where a shelf
item happens to resemble a COCO class — dressing bottles score well, diaper
packs return nothing.

### Why not SKU-110K, which the brief suggests?

**No public pretrained SKU-110K checkpoint exists.** Ultralytics publishes the
dataset YAML and training recipe but no weights, and community repositories
publish code without release assets. Training one needs a ~13 GB dataset and a
GPU. The detector is therefore a deliberately replaceable component:

```bash
# Drop in a SKU-110K fine-tune when you have one -- nothing else changes.
DETECTOR_WEIGHTS=/path/to/sku110k.pt DETECTOR_BACKEND=yolo ./run.sh
```

Full reasoning, including the rejected alternatives, is in
[`docs/technical_report.md`](docs/technical_report.md).

---

## 5. Installation

**Requirements:** Python 3.10 or 3.11, ~6 GB free disk, no GPU needed.

### Linux / macOS

```bash
cd Infilect_Assignment

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements-dev.txt

python scripts/download_models.py     # ~33 MB from GitHub release assets
```

### Windows (PowerShell)

```powershell
cd Infilect_Assignment

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

python scripts\download_models.py
```

### Windows (Command Prompt)

```cmd
cd Infilect_Assignment
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-dev.txt
python scripts\download_models.py
```

> **Smaller install (recommended on CPU-only machines).** On Linux,
> `pip install torch` pulls the CUDA build plus ~3 GB of `nvidia-*` wheels even
> without a GPU. Avoid that with:
> ```bash
> pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
> ```

---

## 6. Running locally

### Fastest path

```bash
./run.sh          # sets up if needed, then starts on http://localhost:8000
```

Open <http://localhost:8000>, drop in a shelf photo, press **Run pipeline**.

### Single-process mode (lowest latency)

```bash
make run                       # or: ./scripts/services.sh start gateway
curl http://localhost:8000/health
make stop
```

### Microservice mode (three processes)

```bash
make run-micro                 # or: ./scripts/services.sh start micro
curl http://localhost:8000/ready | python -m json.tool
make stop
```

Starts the detector on `:8001`, grouping on `:8002` and the gateway on `:8000`
with `PIPELINE_MODE=http`. `/ready` reports the health of all three.

### Manual / Windows equivalents

```bash
# single process
python -m app.gateway.app

# three processes, one per terminal
python -m app.detector.app                                    # :8001
python -m app.grouping.app                                    # :8002
PIPELINE_MODE=http python -m app.gateway.app                  # :8000
```

Windows PowerShell, third terminal:
```powershell
$env:PIPELINE_MODE="http"; python -m app.gateway.app
```

### Production-style serving

```bash
gunicorn --bind 0.0.0.0:8000 --workers 2 --threads 4 \
         --worker-class gthread --timeout 180 \
         "app.gateway.app:create_app()"
```

Each worker loads its own model copy at startup, so no request pays model-load
cost. Size `--workers` by RAM (~1.5 GB per worker), not by core count.

---

## 7. Running with Docker

```bash
docker compose up --build
```

Brings up all three services and publishes the gateway on
<http://localhost:8000>. The gateway waits for the detector and grouping health
checks before accepting traffic.

Single container instead:

```bash
docker compose --profile single up --build gateway-single
```

Scale a block independently:

```bash
docker compose up --build --scale detector=3
```

Smaller CPU-only image (skips ~3 GB of CUDA wheels):

```bash
docker compose build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
```

Model weights are baked into the image at build time, so a container start
needs no network access.

Stop with `docker compose down`.

---

## 8. API

Full reference with every field: **[`docs/api.md`](docs/api.md)**.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web UI |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness incl. downstream blocks |
| `GET` | `/config` | Effective configuration |
| `POST` | `/predict` | **Run the pipeline** |
| `GET` | `/outputs/<id>` | Fetch a visualisation |

### curl

```bash
curl -X POST -F "image=@sample_data/input/1.jpg" http://localhost:8000/predict
```

With parameters:

```bash
curl -X POST \
  -F "image=@sample_data/input/4.jpg" \
  -F "confidence_threshold=0.05" \
  -F "group_threshold=0.75" \
  http://localhost:8000/predict -o result.json
```

### Python

```python
import requests

with open("sample_data/input/1.jpg", "rb") as image:
    r = requests.post("http://localhost:8000/predict",
                      files={"image": image}, timeout=300)
result = r.json()

print(result["summary"])   # {'detection_count': 47, 'group_count': 12, ...}
for d in result["detections"][:3]:
    print(d["detection_id"], d["bbox"], "->", d["group_id"], d["label"])

viz = result["visualization"]
if viz["available"]:
    img = requests.get("http://localhost:8000" + viz["url"]).content
    open("annotated.jpg", "wb").write(img)
```

### Response (abridged)

```json
{
  "status": "success",
  "request_id": "1cc49dbae28043ddb1964e4de3217df2",
  "processing_time_ms": 3297.1,
  "timings_ms": {
    "upload_ms": 2.75, "preprocess_ms": 48.03, "detection_ms": 732.4,
    "grouping_ms": 2477.6, "visualization_ms": 41.45, "total_ms": 3297.1
  },
  "image": { "width": 1125, "height": 2000 },
  "summary": {
    "detection_count": 47, "group_count": 12,
    "largest_group_size": 13, "ocr_used": true
  },
  "detections": [
    {
      "detection_id": "det_001",
      "bbox": { "x1": 0, "y1": 0, "x2": 258, "y2": 165 },
      "confidence": 0.1481,
      "class_name": "product",
      "group_id": "group_004",
      "label": "MERRIES"
    }
  ],
  "groups": [
    {
      "group_id": "group_001", "label": "GOO.N", "label_source": "ocr",
      "label_confidence": 0.923, "member_count": 13,
      "detection_ids": ["det_004", "det_005"], "cohesion": 0.81
    }
  ],
  "visualization": { "available": true, "url": "/outputs/1cc49dba….jpg" }
}
```

`bbox` is always in **original uploaded-image pixels**, regardless of internal
downscaling.

### Errors

```json
{
  "status": "error",
  "request_id": "c6a0bd1f…",
  "error": { "code": "INVALID_IMAGE",
             "message": "Uploaded file is not a valid JPEG/PNG/BMP/WEBP image." }
}
```

`MISSING_IMAGE` · `INVALID_IMAGE` · `INVALID_PARAMETER` · `IMAGE_TOO_LARGE` ·
`NOT_FOUND` · `DETECTION_FAILED` · `GROUPING_FAILED` · `MODEL_LOAD_FAILED` ·
`SERVICE_UNAVAILABLE` · `SERVICE_TIMEOUT`. Stack traces are never returned.

---

## 9. Web UI

<http://localhost:8000> — plain HTML/CSS/JS, no framework.

Drag-and-drop or click to upload · live preview · confidence and grouping
sliders · loading state with elapsed timer · product count, group count and
total time · per-stage timing chips · the colour-coded visualisation · a group
legend with swatches matching the image · the raw JSON with a copy button.
Light and dark themes follow the OS setting.

---

## 10. Batch demo script

Runs the pipeline over every image in `sample_data/input/`:

```bash
make demo                                    # in-process, no server needed
python scripts/run_demo.py                   # same thing
python scripts/run_demo.py --api http://localhost:8000   # through the HTTP API
```

Output per image in `results/`: `<name>_visualization.jpg`,
`<name>_result.json`, plus `summary.json` with the timing table.

**To use your own images:** drop `.jpg`/`.png` files into `sample_data/input/`
and run `make demo`. The script discovers them automatically.

---

## 10B. Evaluating a dataset from Google Drive

`scripts/evaluate_drive_dataset.py` streams a link-shared Drive folder and runs
each image through the pipeline **one at a time** — download, evaluate, write,
delete, next. Peak disk stays at one image no matter how large the dataset.

The run is **resumable**: a JSONL manifest is appended after every image, so an
interrupted run continues where it stopped. A corrupt or unreadable image is
recorded as a failure and the run carries on.

### Three backends

| Backend | Needs | Use when |
| --- | --- | --- |
| `api` | a free Google API key | `drive.google.com` is blocked but `googleapis.com` is reachable |
| `gdown` | `pip install gdown` | normal machine, no key wanted |
| `local` | nothing | the folder is already on disk (dry run) |

```bash
# Link-shared Drive folder, via the Drive API
python scripts/evaluate_drive_dataset.py \
  --source "https://drive.google.com/drive/folders/<FOLDER_ID>?usp=sharing" \
  --backend api --api-key "$GOOGLE_API_KEY"

# Same folder on a laptop, no API key
pip install gdown
python scripts/evaluate_drive_dataset.py --source "<folder link>" --backend gdown

# Drive the running server instead of importing the pipeline
python scripts/evaluate_drive_dataset.py --source "<link>" --backend api \
  --api-key KEY --predict-url http://localhost:8000

# Dry run against a local folder
python scripts/evaluate_drive_dataset.py --source sample_data/input --backend local
```

Useful flags: `--limit N` (stop after N), `--restart` (ignore the manifest),
`--keep-images` (retain downloads), `--confidence` / `--threshold`.

Output per run: `<stem>_result.json` and `<stem>_visualization.jpg` per image,
plus `manifest.jsonl` and `summary.json`.

**Getting an API key** (only for `--backend api`): Google Cloud Console →
enable the Drive API → Credentials → Create API key. The folder itself just
needs to be shared *anyone with the link*; no OAuth, no account access.

## 11. Tests

```bash
make test        # 174 tests, ~1 s, no models needed (blocks are stubbed)
make test-all    # + 5 integration tests that load the real models
```

```
$ make test
174 passed, 5 skipped in 0.96s

$ make test-all
179 passed in 8s
```

Covered: health and readiness · the full `/predict` contract and its
invariants · every error path · **path-traversal and upload-security cases** ·
detector schemas and the retail post-processing rules · OCR normalisation and
the brand-naming discipline · clustering behaviour · colour determinism and
rendering · config parsing · both pipeline topologies.

Integration tests are skipped unless `RUN_INTEGRATION=1`, so CI without weights
stays green.

---

## 12. Performance

4 CPU cores, no GPU, `inproc` mode:

Across all 18 images: mean **2398 ms** end-to-end.

| Stage | Mean |
| --- | --- |
| Upload + validation | ~3 ms |
| Preprocess (decode, downscale) | ~25 ms |
| Detection | 567 ms |
| Grouping (embed + OCR + cluster) | 1789 ms |
| Visualisation | ~20 ms |
| **End-to-end** | **2398 ms** |

Range 1149 ms (46 facings) to 4008 ms (197 facings). Exact per-image numbers:
[`results/summary.json`](results/summary.json). Model load (~3.9 s for all
three models) happens once at startup, never per request. Model load (~3.6 s) happens once at startup, never per request.

### Optimisations applied, with measurements

| Change | Before | After |
| --- | --- | --- |
| OCR every crop → OCR only group representatives | 9037 ms | 3451 ms |
| RapidOCR tuning (`det_limit_side_len=320`, no angle classifier) | 257 ms/crop | 129 ms/crop |
| Pool of single-threaded OCR readers, one per core | 3451 ms | 1694 ms |
| **Grouping stage overall** | **9037 ms** | **1694 ms** |

Plus: models loaded once per process · embeddings batched (32 crops ≈ 90 ms) ·
images downscaled once and reused by both blocks · pooled HTTP connections in
`http` mode · bounded work per request.

Fastest configuration — turn OCR off, losing brand names but dropping grouping
to ~150–300 ms:

```bash
OCR_ENABLED=false ./run.sh
```

---

## 13. Configuration

Everything is an environment variable with a working default. Copy
[`.env.example`](.env.example) to `.env` to override. **No secrets are required
or used.**

| Variable | Default | Notes |
| --- | --- | --- |
| `PIPELINE_MODE` | `inproc` | `inproc` or `http` |
| `DETECTOR_WEIGHTS` | `yoloe-11s-seg-pf.pt` | Path, or a name Ultralytics can fetch |
| `DETECTOR_BACKEND` | `yoloe` | `yoloe` or `yolo` |
| `DETECTION_CONFIDENCE` | `0.05` | Low on purpose — see below |
| `DETECTION_MAX_DET` | `600` | Max facings per image |
| `GROUPING_THRESHOLD` | `0.72` | Higher = more, smaller groups |
| `W_EMBEDDING` / `W_COLOR` / `W_OCR` | `0.55` / `0.45` / `0.60` | Signal weights |
| `OCR_ENABLED` | `true` | `false` is ~10× faster, loses brand names |
| `OCR_SAMPLES_PER_GROUP` | `3` | Crops OCR'd per cluster |
| `OCR_MERGE_MAX_CLUSTER_SHARE` | `0.75` | How far a shared brand token may reach when merging groups |
| `DEVICE` | `cpu` | `cuda` or `0` for GPU |
| `MAX_IMAGE_SIZE_MB` | `15` | Upload limit |
| `MAX_IMAGE_DIM` | `1600` | Long side before inference |
| `LOG_JSON` | `false` | `true` for structured logs |

> **Why `DETECTION_CONFIDENCE=0.05` and not 0.25?** Dense repeated packaging
> produces genuinely low scores. On the Bournvita shelf, real facings score
> 0.20–0.33; at a 0.20 threshold that image returns **5** boxes for ~60 visible
> packs, versus **51** at 0.05. A low threshold is safe here because the retail
> post-processing removes the junk it admits.

---

## 14. Limitations

Stated plainly, because they matter more than the numbers:

1. **Not a retail-trained detector.** A general open-vocabulary model
   repurposed class-agnostically with retail post-processing. A SKU-110K
   fine-tune would beat it.
2. **Recall is good, not exhaustive.** Small, deep-stacked and bottom-shelf
   facings are under-detected. Confidence values are not calibrated
   probabilities.
3. **Groups are *visually similar product groups*,** promoted to brand names
   only where OCR corroborates. Similar packaging across brands can merge; a
   redesigned variant can split. On a **single-brand aisle** the brand can also
   fragment by packaging colour — `OCR_MERGE_MAX_CLUSTER_SHARE` trades that
   against the opposite risk of a flavour word (`ranch`, `italian`) fusing
   different brands. See `docs/technical_report.md` §4.7.
4. **OCR depends on image quality and script.** Latin packaging reads well;
   the Japanese and Cyrillic packaging in the sample set reads poorly, so brand
   naming is uneven. `VITA` rather than `BOURNVITA` is a word-segmentation
   artefact — the system reports the token it actually read.
5. **Accuracy is measured only for detection, and only on SKU-110K.** The 18
   supplied images have no ground truth, so their figures are counts and
   latencies. **The grouping stage has no quantitative evaluation at all** —
   no reachable public dataset carries the brand-group labels it would need.
6. **Group ids are per-image,** not stable across requests.
7. **Docker Compose is not a production cluster** — see §15.

---

## 15. Scalability

**Implemented:** stateless gateway behind any load balancer · detection and
grouping independently deployable and scalable (`docker compose up --scale
detector=3`) · separate health checks and resource profiles per block ·
connection pooling · bounded work per request · bounded output storage.

**Proposed, not implemented** — at ~2–3 s per image, synchronous HTTP is the
wrong shape above a handful of concurrent users:

- Async job queue (Celery/RQ + Redis) with `/predict` returning `202` + job id
- Kubernetes with an HPA on queue depth, GPU node pool for detector pods
  (a T4 would take detection from ~700 ms to ~30 ms)
- Triton/TorchServe with dynamic batching for the embedding model
- S3/GCS with presigned URLs instead of a local `outputs/` directory
- Perceptual-hash caching for repeated shelf audits
- Prometheus histograms per stage (the `Timings` object already collects them)

---

## 16. Troubleshooting

**Model weights missing / `MODEL_LOAD_FAILED`**
```bash
python scripts/download_models.py        # re-fetch into models/
```
Weights come from `https://github.com/ultralytics/assets/releases`. Behind a
corporate proxy, set `HTTPS_PROXY` first.

**`ModuleNotFoundError: No module named 'app'`**
Run from the project root, not from `app/` or `scripts/`.

**Port 8000 already in use**
```bash
./scripts/services.sh stop               # stop a previous run
PORT=8080 python -m app.gateway.app      # or use another port
```

**`ImportError: libGL.so.1` / `libxcb.so.1` (headless Linux servers)**
Ultralytics depends on the GUI build of OpenCV, and both OpenCV distributions
install into the same `cv2/` directory, so the headless build gets shadowed.
`./run.sh` and `make setup` detect and fix this automatically. To do it by hand:
```bash
pip uninstall -y opencv-python opencv-python-headless
pip install --no-deps opencv-python-headless
```
Nothing in this project uses OpenCV's GUI functions.

**Very few detections**
Lower the threshold: `-F "confidence_threshold=0.03"`, or set
`DETECTION_CONFIDENCE=0.03`.

**Everything lands in one group / groups are too fragmented**
Raise or lower `group_threshold` (default `0.72`). Higher splits more.

**Too slow**
`OCR_ENABLED=false` (~10× faster grouping, loses brand names), lower
`MAX_IMAGE_DIM`, or set `DEVICE=cuda` with a GPU.

**Groups have no brand names**
Expected when OCR cannot corroborate one — see §14.3. Check `"ocr_used"` and
each group's `label_source` in the response.

**Microservice mode: `SERVICE_UNAVAILABLE`**
```bash
curl http://localhost:8001/health && curl http://localhost:8002/health
./scripts/services.sh status
tail .run/detector.log .run/grouping.log
```

**Windows: `run.sh` / `make` not found**
Use the manual commands in §6; both work on Windows unchanged.

---

## 17. Project layout

```
Infilect_Assignment/
├── app/
│   ├── common/            config · logging · errors · utils · Flask helpers
│   ├── detector/          ProductDetector, retail post-processing, service
│   ├── grouping/          embeddings · OCR · clustering, service
│   ├── visualization/     colour-coded renderer
│   └── gateway/           public API, web UI, orchestration, both transports
├── web/                   index.html · styles.css · app.js
├── tests/                 118 tests (113 fast + 5 integration)
├── scripts/
│   ├── evaluate_sku110k.py  zero-shot mAP/precision/recall vs SKU-110K
│   ├── evaluate_drive_dataset.py  stream a Drive folder, one image at a time
│   ├── download_models.py fetch weights from GitHub release assets
│   ├── run_demo.py        batch demo, in-process or via the API
│   ├── services.sh        start/stop/status for local services
│   └── make_submission.sh build the submission archive
├── sample_data/
│   ├── input/             18 real shelf photographs
│   └── output/            annotated visualisations + JSON results
├── docs/
│   ├── Research_Paper_Retail_Shelf_AI.docx   formal paper (Word)
│   ├── figures/             paper figures (regenerable)
│   ├── research_document.md  abstract · gaps · papers & patents · datasets ·
│   │                         methodology · algorithms · flowcharts · results
│   ├── architecture.md    services, data flow, module layout, failure modes
│   ├── api.md             full API reference + per-block contracts
│   └── technical_report.md design decisions, benchmarks, alternatives
├── results/               18 annotated visualisations + JSON + summary
├── models/                weights (gitignored, downloaded)
├── outputs/               generated visualisations (gitignored)
├── Dockerfile · docker-compose.yml
├── requirements.txt · requirements-dev.txt · .env.example
├── Makefile · run.sh
└── SUBMISSION_CHECKLIST.md
```

---

## Further reading

- **[`docs/Research_Paper_Retail_Shelf_AI.docx`](docs/Research_Paper_Retail_Shelf_AI.docx)**
  — the formal research paper (Word): abstract, prior-art analysis of patents
  and literature, system architecture, methodology, experimental evaluation
  with figures, and industrial applicability. Figures are regenerable with
  `python scripts/make_paper_figures.py`.
- **[`docs/research_document.md`](docs/research_document.md)** — the research
  write-up: abstract, research gaps, related papers and patents, datasets,
  methodology, algorithms, flowcharts, the full 18-image results with
  visualisations, and a root-cause failure analysis of the four defects that
  held-out testing exposed.
- **[`docs/technical_report.md`](docs/technical_report.md)** — why each model
  was chosen, what was benchmarked and rejected, alternatives compared,
  limitations in full.
- **[`docs/architecture.md`](docs/architecture.md)** — services, data flow,
  module boundaries, failure behaviour, observability.
- **[`docs/api.md`](docs/api.md)** — every endpoint, every field, per-block
  JSON contracts.
