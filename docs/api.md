# API Reference

Base URL (local): `http://localhost:8000`

Every response is JSON except `GET /` (HTML) and `GET /outputs/<id>` (JPEG).
Every response carries an `X-Request-ID` header, which is also the `request_id`
field in the body and the correlation id in the server logs.

**No filesystem paths are exchanged with a client in either direction.** The
image is uploaded in the request body; the visualisation comes back as a URL
this application serves.

---

## Endpoints at a glance

| Method | Path             | Purpose                                            |
| ------ | ---------------- | -------------------------------------------------- |
| `GET`  | `/`              | Web UI                                              |
| `GET`  | `/health`        | Liveness of this service (cheap, never calls downstream) |
| `GET`  | `/ready`         | Readiness, including the detection and grouping blocks |
| `GET`  | `/config`        | Effective non-sensitive runtime configuration       |
| `POST` | `/predict`       | **Run the pipeline on an image**                    |
| `GET`  | `/outputs/<id>`  | Fetch a generated visualisation                     |

Internal service endpoints (only exposed in `http` mode): `POST /detect` on the
detector, `POST /group` on the grouping service. Both are documented at the
bottom of this page.

---

## `POST /predict`

Runs detection → grouping → visualisation and returns the result.

### Request

`Content-Type: multipart/form-data`

| Field                  | Type   | Required | Default | Description |
| ---------------------- | ------ | -------- | ------- | ----------- |
| `image`                | file   | **yes**  | –       | JPEG, PNG, BMP or WEBP; ≤ 15 MB |
| `confidence_threshold` | float  | no       | `0.05`  | Detector confidence cutoff, `0.01`–`0.99`. Lower finds more products on dense shelves. |
| `group_threshold`      | float  | no       | `0.72`  | Similarity cutoff for merging two products into a group, `0.05`–`0.99`. Higher = more, smaller groups. |
| `visualize`            | bool   | no       | `true`  | Set `false` to skip rendering and save ~40 ms. |

Validation order: file present → size → extension → **magic bytes** → decodable.
A `.jpg` file containing anything other than a real image is rejected.

### Example — curl

```bash
curl -X POST \
  -F "image=@sample_data/input/1.jpg" \
  http://localhost:8000/predict
```

With parameters, saving the response:

```bash
curl -X POST \
  -F "image=@sample_data/input/4.jpg" \
  -F "confidence_threshold=0.05" \
  -F "group_threshold=0.75" \
  http://localhost:8000/predict -o result.json
```

### Example — Python

```python
import requests

with open("sample_data/input/1.jpg", "rb") as image:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"image": image},
        data={"confidence_threshold": 0.05, "group_threshold": 0.72},
        timeout=300,
    )

response.raise_for_status()
result = response.json()

print(result["summary"])            # {'detection_count': 47, 'group_count': 12, ...}
for detection in result["detections"][:3]:
    print(detection["detection_id"], detection["bbox"], detection["group_id"])

# Download the visualisation via its URL -- never a server path.
visualization = result["visualization"]
if visualization["available"]:
    image_bytes = requests.get("http://localhost:8000" + visualization["url"]).content
    open("annotated.jpg", "wb").write(image_bytes)
```

### Example — browser

Open `http://localhost:8000`, drop in a shelf photo, press **Run pipeline**.
The page shows the product count, group count, per-stage timings, the
colour-coded visualisation and the raw JSON.

### Success response — `200 OK`

```json
{
  "status": "success",
  "request_id": "1cc49dbae28043ddb1964e4de3217df2",
  "processing_time_ms": 3437.26,
  "timings_ms": {
    "upload_ms": 2.75,
    "preprocess_ms": 48.03,
    "detection_ms": 804.78,
    "grouping_ms": 2539.65,
    "visualization_ms": 41.45,
    "total_ms": 3437.26
  },
  "image": {
    "width": 1125,
    "height": 2000,
    "processed_width": 900,
    "processed_height": 1600
  },
  "parameters": {
    "confidence_threshold": 0.05,
    "group_threshold": 0.72,
    "visualize": true
  },
  "summary": {
    "detection_count": 47,
    "group_count": 12,
    "largest_group_size": 13,
    "ocr_used": true,
    "embedding_used": true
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
      "group_id": "group_001",
      "label": "GOO.N",
      "label_source": "ocr",
      "label_confidence": 0.923,
      "member_count": 13,
      "detection_ids": ["det_004", "det_005", "det_011"],
      "cohesion": 0.81
    },
    {
      "group_id": "group_002",
      "label": "group_002",
      "label_source": "cluster",
      "label_confidence": 0.0,
      "member_count": 6,
      "detection_ids": ["det_007", "det_008"],
      "cohesion": 0.885
    }
  ],
  "models": {
    "detector": "yoloe-11s-seg-pf.pt",
    "detector_backend": "ultralytics-yoloe"
  },
  "visualization": {
    "available": true,
    "url": "/outputs/1cc49dbae28043ddb1964e4de3217df2.jpg"
  }
}
```

### Field reference

**`detections[]`** — one entry per detected product facing.

| Field          | Type   | Notes |
| -------------- | ------ | ----- |
| `detection_id` | string | `det_001`, `det_002`, … assigned in shelf reading order (top row first, left to right). |
| `bbox`         | object | `x1,y1,x2,y2` in **original uploaded-image pixels**, regardless of internal downscaling. Origin is top-left; `x1 < x2` and `y1 < y2` always. |
| `confidence`   | float  | Detector score, `0`–`1`. |
| `class_name`   | string | Always `"product"` — see the note on class-agnostic detection below. |
| `group_id`     | string | The group this product belongs to. **This is the assignment's core output.** |
| `label`        | string | Display name: the `group_id`, or a brand name when OCR evidence supports one. |

**`groups[]`** — one entry per product group.

| Field              | Type   | Notes |
| ------------------ | ------ | ----- |
| `group_id`         | string | `group_001`, `group_002`, … ordered by size, largest first. |
| `label`            | string | Brand name if OCR corroborated one, otherwise the `group_id`. |
| `label_source`     | string | `"ocr"` when the label is a brand name backed by text evidence; `"cluster"` when it is a synthetic id. **Never trust a name whose source is `cluster`.** |
| `label_confidence` | float  | Mean OCR confidence backing the label; `0.0` when `label_source` is `cluster`. |
| `member_count`     | int    | Number of detections in the group. |
| `detection_ids`    | array  | The members. |
| `cohesion`         | float  | Mean pairwise similarity inside the group, `0`–`1`. A useful quality signal: low cohesion means the group is loose. |

**Invariants you can rely on**

- Every `detection_id` appears in exactly one group.
- `sum(groups[].member_count) == len(detections)`.
- `summary.detection_count == len(detections)` and `summary.group_count == len(groups)`.
- Group ids are contiguous from `group_001`.

> **Note on `class_name`.** The detector is run class-agnostically: its own
> category labels ("bottle", "book", "person" on a printed baby face) carry no
> retail meaning, so they are discarded and every detection is reported as
> `product`. Product *identity* is expressed by `group_id`, not by a class.

> **Note on `label`.** A brand name is only produced when at least two
> different crops in the group independently read the same alphabetic token
> at ≥ 0.80 OCR confidence. Otherwise the group keeps its `group_00N` name.
> The system never guesses or invents a brand.

### Error response

All errors share one envelope:

```json
{
  "status": "error",
  "request_id": "c6a0bd1f34924348ad31bdf3b1f583d8",
  "error": {
    "code": "INVALID_IMAGE",
    "message": "Uploaded file is not a valid JPEG/PNG/BMP/WEBP image."
  }
}
```

| HTTP | `error.code`          | Cause |
| ---- | --------------------- | ----- |
| 400  | `MISSING_IMAGE`       | No `image` part in the request. |
| 400  | `INVALID_IMAGE`       | Not an image, corrupt, or a disallowed extension. |
| 400  | `INVALID_PARAMETER`   | A parameter is non-numeric or out of range. |
| 413  | `IMAGE_TOO_LARGE`     | Upload exceeds `MAX_IMAGE_SIZE_MB`. |
| 404  | `NOT_FOUND`           | Unknown route, or unknown/expired visualisation id. |
| 500  | `DETECTION_FAILED`    | The detector raised on this image. |
| 500  | `GROUPING_FAILED`     | The grouping stage raised on this image. |
| 503  | `MODEL_LOAD_FAILED`   | Weights missing or unreadable at startup. |
| 503  | `SERVICE_UNAVAILABLE` | (`http` mode) a downstream service is unreachable. |
| 504  | `SERVICE_TIMEOUT`     | (`http` mode) a downstream service exceeded `SERVICE_TIMEOUT_S`. |

Stack traces are logged server-side and never returned. Setting
`DEBUG_ERRORS=true` adds the exception text to 500 responses — for local
debugging only.

---

## `GET /health`

Liveness. Deliberately cheap: it never calls the detector or grouping blocks,
so a load balancer can poll it frequently.

```json
{
  "status": "ok",
  "service": "infilect-ai-pipeline",
  "pipeline_mode": "inproc",
  "device": "cpu"
}
```

## `GET /ready`

Readiness. Reports each pipeline block. Returns `503` with
`"status": "degraded"` if a block is unreachable — use this, not `/health`, to
gate traffic.

```json
{
  "status": "ok",
  "service": "infilect-ai-pipeline",
  "pipeline_mode": "http",
  "blocks": {
    "detection": {
      "status": "ok", "mode": "http", "url": "http://127.0.0.1:8001",
      "service": "detector", "backend": "ultralytics-yoloe",
      "model": "yoloe-11s-seg-pf.pt", "device": "cpu"
    },
    "grouping": {
      "status": "ok", "mode": "http", "url": "http://127.0.0.1:8002",
      "service": "grouping", "embedding_model": "yolo11n-cls.pt",
      "embedding_available": true, "ocr_engine": "rapidocr-onnxruntime",
      "ocr_available": true, "threshold": 0.72
    }
  }
}
```

## `GET /config`

The effective runtime configuration. Only non-sensitive values, and weights are
reported as bare filenames so no server directory layout leaks.

## `GET /outputs/<output_id>`

Returns the generated visualisation as `image/jpeg`.

`output_id` is always `<request_id>.jpg`, where `request_id` is
**server-generated**. The id is pattern-checked and the resolved path is
verified to sit inside the output directory, so traversal attempts
(`../../etc/passwd`) return `404`.

---

## Internal service contracts

These are the per-block JSON formats the assignment asks for. They are also
what the gateway sends in `http` mode. Images travel base64-encoded **inside
the request body**, which is what lets the blocks run on separate hosts with no
shared filesystem.

### Detector — `POST http://detector:8001/detect`

Request:

```json
{
  "image_b64": "<base64 JPEG bytes>",
  "confidence": 0.05
}
```

Response:

```json
{
  "status": "success",
  "detections": [
    {
      "detection_id": "det_001",
      "bbox": { "x1": 100, "y1": 50, "x2": 230, "y2": 300 },
      "confidence": 0.91,
      "class_id": 0,
      "class_name": "product"
    }
  ],
  "count": 1,
  "model": "yoloe-11s-seg-pf.pt",
  "backend": "ultralytics-yoloe",
  "inference_ms": 804.78
}
```

`GET /health` on the detector returns its backend, model and device.

### Grouping — `POST http://grouping:8002/group`

Request (the detector's boxes, plus the same image):

```json
{
  "image_b64": "<base64 JPEG bytes>",
  "detections": [
    { "detection_id": "det_001", "bbox": { "x1": 100, "y1": 50, "x2": 230, "y2": 300 } }
  ],
  "threshold": 0.72
}
```

Response:

```json
{
  "status": "success",
  "groups": [
    {
      "group_id": "group_001",
      "label": "GOO.N",
      "label_source": "ocr",
      "label_confidence": 0.923,
      "member_count": 13,
      "detection_ids": ["det_004", "det_005"],
      "cohesion": 0.81
    }
  ],
  "assignments": { "det_004": "group_001", "det_005": "group_001" },
  "group_count": 1,
  "ocr_used": true,
  "embedding_used": true,
  "threshold": 0.72,
  "grouping_ms": 2539.65
}
```

`assignments` is the detection → group map; `groups` is the same information
grouped the other way. Both are returned so neither the gateway nor a client
has to invert the mapping.

### Request-id propagation

The gateway forwards its `X-Request-ID` to both services, so one prediction
produces correlated log lines across all three processes:

```
[gateway]  [947ff977…] prediction started
[detector] [947ff977…] detection complete
[grouping] [947ff977…] grouping complete
[gateway]  [947ff977…] prediction complete
```
