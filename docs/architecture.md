# Architecture

## 1. The problem

Given a photo of a retail shelf, return:

1. a bounding box for **every** product facing, and
2. a **group id** shared by facings of the same product/brand,

as JSON, with a colour-coded visualisation, fast, over an API that can scale.

A shelf photo is an unusually hostile input for an off-the-shelf detector:
50–200 objects, heavily occluded, near-identical neighbours, and reflective
packaging. The design below is shaped by that.

---

## 2. Block diagram

```
                     ┌────────────────────────┐
                     │  Browser / API client  │
                     └───────────┬────────────┘
                                 │  multipart/form-data (image bytes)
                                 ▼
  ┌──────────────────────────────────────────────────────────────┐
  │                    FLASK API GATEWAY  :8000                  │
  │                                                              │
  │   GET  /            web UI            GET  /health           │
  │   POST /predict     pipeline          GET  /ready            │
  │   GET  /outputs/id  visualisation     GET  /config           │
  │                                                              │
  │   upload validation · decode · downscale · orchestration     │
  │   rescale boxes to original coords · response assembly       │
  └───────┬──────────────────────────────────────┬───────────────┘
          │  image_b64                           │  image_b64 + detections
          │  (JSON over HTTP)                    │  (JSON over HTTP)
          ▼                                      ▼
  ┌───────────────────────┐            ┌──────────────────────────┐
  │ DETECTION SVC  :8001  │  boxes     │  GROUPING SVC     :8002  │
  │                       │───────────▶│                          │
  │ YOLOE-11s (prompt-    │            │  crop  →  CNN embedding  │
  │ free, class-agnostic) │            │        →  colour hist.   │
  │ + retail post-proc:   │            │        →  OCR (optional) │
  │   · area filter       │            │  fuse  →  similarity     │
  │   · containment NMS   │            │  cluster (agglomerative) │
  │   · reading order     │            │  assign group ids        │
  └───────────────────────┘            └──────────┬───────────────┘
                                                  │ groups + assignments
                                                  ▼
                                       ┌──────────────────────────┐
                                       │  VISUALISATION (module)  │
                                       │  colour per group id     │
                                       │  boxes · labels · legend │
                                       └──────────┬───────────────┘
                                                  │ writes outputs/<request_id>.jpg
                                                  ▼
                                       JSON response + /outputs/<id> URL
```

Visualisation is a **library module, not a service**. It is pure CPU drawing
with no model, and it needs the same image the gateway already holds in memory.
Making it a fourth service would mean shipping the image over the wire a third
time to save nothing.

---

## 3. Two topologies, one codebase

`PIPELINE_MODE` selects how the gateway reaches the two model-backed blocks.
The stage code is identical either way; only the transport changes.

| | `inproc` (default) | `http` |
| --- | --- | --- |
| Processes | 1 | 3 |
| Transport | direct Python call | JSON over HTTP |
| Image serialisation | none | base64 JPEG in the body |
| Measured overhead | – | ~150–300 ms per request |
| Scaling | replicate whole app | replicate each block independently |
| Best for | laptops, demos, lowest latency | production, GPU detector workers |

This is deliberate rather than a hedge. The assignment asks for both *minimum
latency* and *microservices*, and those pull in opposite directions: splitting
the pipeline into services costs a base64 encode plus two HTTP round-trips per
request. Rather than pick one and argue, the boundary is an interface
(`DetectionClient` / `GroupingClient`) with two implementations, so the same
code demonstrates both and the tradeoff is measurable instead of theoretical.

```python
# app/gateway/pipeline.py
def build_clients(settings):
    if settings.pipeline_mode == "http":
        return HttpDetectionClient(settings), HttpGroupingClient(settings)
    return InProcessDetectionClient(settings), InProcessGroupingClient(settings)
```

---

## 4. Data flow of one request

```
1. upload         multipart part → bytes            ~3 ms
   validate       size → extension → magic bytes → decodable
2. preprocess     decode BGR, downscale long side to MAX_IMAGE_DIM   ~20-50 ms
                  (scale factor remembered)
3. detection      YOLOE forward pass at imgsz=960                  ~400-1900 ms
                  → area filter → containment suppression
                  → reading-order sort → det_001 … det_NNN
4. grouping       crop every box                                   ~250-3400 ms
                  pass 1: CNN embed + colour hist → cluster
                  pass 2: OCR group representatives → merge + label
                  → group_001 … group_0NN  +  detection→group map
5. visualise      draw boxes, per-group colour, labels, legend       ~40-55 ms
                  save outputs/<request_id>.jpg
6. respond        rescale boxes by 1/scale → ORIGINAL image pixels
                  assemble JSON, expose visualisation as a URL
```

Step 6 matters for correctness: inference runs on a downscaled image for speed,
but every coordinate in the response is in the pixel space of the file the
client uploaded, so a client can draw boxes on its own copy.

---

## 5. Why no hardcoded paths

The assignment calls this out explicitly, so it is enforced in three places:

| Direction | Mechanism |
| --- | --- |
| Client → gateway | The image arrives as `multipart/form-data` bytes. The server never opens a client-supplied path. |
| Gateway → services | The image is base64-encoded **inside the JSON body**. No shared volume, so the blocks can sit on different hosts. |
| Gateway → client | The visualisation is returned as `/outputs/<request_id>.jpg`, a route this app serves. The output directory never appears in a response. |

Output filenames are built from a **server-generated** UUID, never from the
upload filename, so a file called `../../evil.jpg` has no effect. The
`/outputs/<id>` route additionally pattern-checks the id and verifies the
resolved path is inside the output directory.

---

## 6. Module layout

```
app/
├── common/            cross-cutting concerns, no ML
│   ├── config.py      every tunable, env-driven, one frozen dataclass
│   ├── logging.py     request-scoped ids + per-stage Timings
│   ├── errors.py      typed errors → HTTP status + stable error code
│   ├── service.py     shared Flask wiring (request ids, error handlers)
│   └── utils.py       validation, decode, resize, transport, box maths
│
├── detector/          BLOCK 1
│   ├── detector.py    ProductDetector interface + Ultralytics backend
│   ├── postprocess.py retail-specific box cleanup (the interesting part)
│   ├── schemas.py     BBox / Detection / DetectionResult
│   └── app.py         Flask microservice (POST /detect)
│
├── grouping/          BLOCK 2
│   ├── grouper.py     ProductGrouper interface + similarity backend
│   ├── embeddings.py  CNN embedding + colour histogram
│   ├── ocr.py         optional OCR, pooled readers, brand-token rules
│   ├── schemas.py     ProductGroup / GroupingResult
│   └── app.py         Flask microservice (POST /group)
│
├── visualization/     BLOCK 3
│   └── renderer.py    deterministic per-group colours, boxes, legend
│
└── gateway/           PUBLIC ENTRY POINT
    ├── app.py         application factory, loads models once
    ├── routes.py      /, /predict, /health, /ready, /config, /outputs
    ├── pipeline.py    DetectionClient / GroupingClient + both transports
    └── schemas.py     the public response contract
```

Both ML blocks sit behind an abstract base class, so replacing a model is a
new subclass plus an environment variable:

```python
class ProductDetector(ABC):
    @abstractmethod
    def detect(self, image, *, confidence=None) -> DetectionResult: ...

class ProductGrouper(ABC):
    @abstractmethod
    def group(self, image, detections, *, threshold=None) -> GroupingResult: ...
```

---

## 7. Model lifecycle

Models are loaded **once per process**, at application-factory time, and held
for the process lifetime behind a module-level singleton guarded by a lock:

```python
def get_detector(settings=None) -> ProductDetector:
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = _BACKENDS[cfg.detector_backend](cfg)
    return _instance
```

Consequences:

- A request never pays model-construction cost (~3.6 s for all three models).
- Gunicorn `--preload` is *not* used: each worker loads its own copy, which
  costs memory but avoids sharing non-fork-safe CUDA/ONNX state.
- Ultralytics predictors are not thread-safe, so inference is serialised with a
  lock inside the backend. Concurrency comes from worker *processes*, not
  threads. The OCR engine instead keeps one reader per worker thread, which is
  why it can run genuinely in parallel.

---

## 8. Failure behaviour

The pipeline degrades rather than failing whenever it sensibly can:

| Failure | Behaviour |
| --- | --- |
| OCR engine missing or broken | Logged once; grouping continues on visual features. Groups keep `group_00N` names. |
| Embedding model fails to load | Logged; grouping falls back to colour histograms alone. |
| Visualisation fails | Prediction still returns; `visualization.available = false`. |
| Zero detections | `200 OK` with empty `detections`/`groups`. An empty shelf is a valid answer, not an error. |
| Detector fails on an image | `500 DETECTION_FAILED`, details logged server-side only. |
| Downstream service down (`http`) | `503 SERVICE_UNAVAILABLE` naming the block. |
| Downstream timeout (`http`) | `504 SERVICE_TIMEOUT`. |
| Weights missing at startup | `503 MODEL_LOAD_FAILED` with a message pointing at `models/`. |

Only the grouping and detection stages can fail the request; everything else is
best-effort.

---

## 9. Observability

Every request gets an id (generated, or propagated from `X-Request-ID`), which
is attached to every log line via a `contextvars` filter and forwarded to the
downstream services. One prediction is therefore greppable across all three
processes:

```
19:40:55 INFO [gateway]  [947ff977…] prediction started  image_w=1125 image_h=2000
19:40:55 INFO [detector] [947ff977…] detection complete  detections=51 inference_ms=556.2
19:40:58 INFO [grouping] [947ff977…] grouping complete   groups=15 ocr_used=True
19:40:58 INFO [gateway]  [947ff977…] prediction complete detections=51 groups=15 total_ms=3537
```

`LOG_JSON=true` switches to one JSON object per line for log shipping. Image
contents are never logged — only dimensions and byte counts.
