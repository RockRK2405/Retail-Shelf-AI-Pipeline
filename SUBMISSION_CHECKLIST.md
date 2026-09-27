# Submission Checklist

Retail Shelf AI Pipeline — Infilect AI Intern assignment.

---

## 1. How to run locally (fastest path)

```bash
unzip Infilect_Assignment_<date>.zip
cd Infilect_Assignment

python3 -m venv .venv
source .venv/bin/activate              # Windows: .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements-dev.txt

python scripts/download_models.py      # ~33 MB from public GitHub release assets
python -m app.gateway.app              # or: ./run.sh
```

Open <http://localhost:8000>, drop in a shelf photo, press **Run pipeline**.

Sample images to try are already in `sample_data/input/`.

> **Tip (CPU-only machines):** add
> `--extra-index-url https://download.pytorch.org/whl/cpu` to the pip install
> to skip ~3 GB of unused CUDA wheels.

### Microservice mode (three processes)

```bash
./scripts/services.sh start micro      # detector :8001, grouping :8002, gateway :8000
curl http://localhost:8000/ready | python -m json.tool
./scripts/services.sh stop
```

## 2. How to run with Docker

```bash
docker compose up --build              # all three services; gateway on :8000
docker compose --profile single up --build gateway-single   # single container
docker compose up --build --scale detector=3                # scale one block
docker compose down
```

## 3. API command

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

Other endpoints: `GET /health`, `GET /ready`, `GET /config`,
`GET /outputs/<id>`, `GET /` (web UI).

## 4. Where visualisation outputs are stored

| Location | What |
| --- | --- |
| **`results/`** | **Pre-generated annotated images for all 5 sample shelves — included in the archive.** `*_visualization.jpg` plus `*_result.json` and `summary.json`. |
| `outputs/` | Visualisations generated at run time, one per request, named `<request_id>.jpg`. Gitignored and not in the archive. |
| `GET /outputs/<id>` | How a client fetches one. The response returns a **URL**, never a server path. |

Regenerate everything with `python scripts/run_demo.py`.

## 5. Test command

```bash
pytest tests/ -q                       # 147 tests, ~0.8 s, no models needed
RUN_INTEGRATION=1 pytest tests/ -q     # + 5 tests that load the real models
```

## 6. Expected result

`make test`:
```
147 passed, 5 skipped in 0.82s
```

`RUN_INTEGRATION=1 pytest tests/ -q`:
```
152 passed in 7.2s
```

`python scripts/run_demo.py`:
```
1.jpg     47 products   12 groups   det 1059ms  grp 2626ms  total 3774ms  brands: GOO.N, MERRIES, YOKOSUN
2.jpg     36 products    8 groups   det  713ms  grp 1106ms  total 1860ms  brands: MERRIES
3.jpg     46 products    8 groups   det  362ms  grp  786ms  total 1183ms  brands: SENI
4.jpg     51 products   14 groups   det  394ms  grp 1394ms  total 1824ms  brands: VITA
5.jpg    197 products   32 groups   det 1028ms  grp 3341ms  total 4396ms  brands: KOOSHY, RANCH

Mean end-to-end latency: 2607 ms
```

`curl .../predict` returns `"status": "success"` with a `bbox` and a `group_id`
for every detection, per-stage timings, and a `visualization.url`.

Exact numbers vary with hardware; counts should be stable for the same inputs.

## 7. Files included in the submission

```
Infilect_Assignment/
├── README.md                     start here — setup, API, results, limitations
├── SUBMISSION_CHECKLIST.md       this file
├── docs/
│   ├── research_document.md      abstract, gaps, papers/patents, datasets,
│   │                             methodology, algorithms, flowcharts, results
│   ├── technical_report.md       design decisions, benchmarks, alternatives
│   ├── architecture.md           services, data flow, failure modes
│   └── api.md                    full API reference + per-block JSON contracts
├── app/
│   ├── common/                   config · logging · errors · utils · Flask helpers
│   ├── detector/                 ProductDetector + retail post-processing + service
│   ├── grouping/                 embeddings · OCR · clustering + service
│   ├── visualization/            colour-coded renderer
│   └── gateway/                  public API, web UI, orchestration
├── web/                          index.html · styles.css · app.js
├── tests/                        152 tests
├── scripts/                      download_models · run_demo · services · make_submission
├── sample_data/
│   ├── input/                    5 real shelf photographs
│   └── (annotated outputs live in results/)
├── Dockerfile, docker-compose.yml, .dockerignore
├── requirements.txt, requirements-dev.txt, .env.example
├── Makefile, run.sh, .gitignore
└── models/.gitkeep, outputs/.gitkeep
```

## 8. Files excluded, and why

| Excluded | Why |
| --- | --- |
| `.git/` | History is not part of the deliverable. |
| `.venv/` | Machine-specific; recreated by `pip install -r requirements-dev.txt`. |
| `models/*.pt` | ~33 MB of third-party weights, not ours to redistribute. `python scripts/download_models.py` fetches them from public GitHub release assets. |
| `outputs/*.jpg` | Runtime artefacts. Sample outputs are kept in `results/`. |
| `__pycache__/`, `.pytest_cache/` | Build/test caches. |
| `.env` | Local overrides. `.env.example` documents every variable. |
| `.run/`, `*.log` | Local PID files and logs. |

**No secrets are included, and none are required.** The project calls no
external API and needs no credentials.

## 9. Not published publicly

Per the assignment: the code has **not** been pushed to GitHub or any public
platform. No git remote is configured. `.gitignore` excludes weights, outputs
and local configuration.

## 10. Build the archive

```bash
./scripts/make_submission.sh       # or: make zip
```

Writes `../Infilect_Assignment_<YYYYMMDD>.zip`, prints its size and file count,
verifies the key files are present, and leaves the project directory fully
runnable.

---

## Reviewer quick-check

| Check | Where |
| --- | --- |
| Flask server works | `python -m app.gateway.app` → <http://localhost:8000> |
| `/health` works | `curl localhost:8000/health` |
| `/predict` works | `curl -X POST -F "image=@sample_data/input/1.jpg" localhost:8000/predict` |
| Image upload works | Web UI at `/`, or the curl above |
| No hardcoded client-server paths | Multipart in, base64-in-body between services, URL out — `docs/architecture.md` §5 |
| Detection works | 36–197 facings per sample image |
| Grouping works | 8–32 groups per sample image |
| Unique group ids | `group_001` … `group_0NN`, every detection assigned exactly one |
| Visualisation generated | `results/*_visualization.jpg` |
| Colour-coded boxes | One generated colour per group + legend |
| Browser displays output | Web UI shows the image, counts, timings and JSON |
| Clean JSON | `docs/api.md`, `results/*_result.json` |
| Errors handled | `tests/test_api.py`, `docs/api.md` error table |
| Tests pass | `pytest tests/ -q` → 147 passed |
| Architecture documented | `docs/architecture.md` |
| API documented | `docs/api.md` |
| Technical report | `docs/technical_report.md` |
| Docker configuration | `Dockerfile`, `docker-compose.yml` |
| `.env.example` present | Yes, fully commented |
| Models load once | `get_detector()` singleton — `docs/architecture.md` §7 |
| Latency measured | `timings_ms` in every response; tables in README §12 |
| Limitations documented | README §14, `docs/technical_report.md` §11 |
