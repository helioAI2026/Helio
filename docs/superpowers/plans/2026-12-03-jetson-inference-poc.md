# Jetson inference PoC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python 3.6 server on the Jetson Nano that takes one photo, runs YuNet + `eye_state.onnx` on the GPU (TensorRT), returns JSON, and streams every request, log line and vital sign to a live page it serves itself.

**Architecture:** A `helio_jetson` package of pure numpy/OpenCV logic (YuNet decode, eye crops, pipeline) behind a small `Runner` interface: `OrtRunner` on the Mac (tests, local runs), `TrtRunner` on the Jetson (TensorRT 8.2 + `ctypes` cudart). `server.py` (stdlib `http.server`) wraps the pipeline, keeps an in-memory event hub, and serves `/infer`, `/events` (SSE), `/annotated/<id>.jpg` and the single-file page.

**Tech Stack:** Python 3.6 stdlib, numpy 1.13, OpenCV 4.1.1, TensorRT 8.2.1 (Jetson); onnxruntime + pytest on the Mac (Python 3.14, `uv`).

**Spec:** `docs/superpowers/specs/2026-12-03-jetson-inference-poc-design.md`

## Global Constraints

- All code under `jetson/` must parse as **Python 3.6**: no dataclasses, no `X | None`, no walrus, no `from __future__ import annotations`; f-strings are fine.
- Jetson numpy is **1.13.3**: no `np.random.default_rng`, no `np.isin`; keep to basic array ops.
- Jetson OpenCV is **4.1.1**: no `cv2.FaceDetectorYN`. `cv2.dnn.NMSBoxes`, `imdecode`, `imencode`, `resize`, drawing are fine.
- No third-party packages on the Jetson beyond numpy, cv2, tensorrt. No external resources in the page (no CDN, no web fonts).
- Pre/post-processing values: `EYE_CROP_SCALE = 0.6`, `MIN_EYE_DISTANCE_PX = 12`, crop `INTER_AREA` to 64×64, `/255`, `p_closed = mean(valid eyes)`, `CLOSED` when `p_closed > 0.5`, YuNet `score_threshold = 0.7`, `nms_threshold = 0.3`, YuNet input fixed `1×3×640×640`.
- Server port **8080**; max upload **10 MB**; keep the last **50** annotated images.
- Page text in **Portuguese**. Verdict strings in JSON: `OPEN`, `CLOSED`, `NO_FACE`.
- Never show simulated data on the page.
- Photos of the user (`jetson/samples/`) are never committed (already in `.gitignore`).
- Commits: no Claude co-author line (user rule).

## Review Focus

1. **Huge or portrait phone photos** (4032×3024, EXIF-rotated): must still detect the face; letterbox keeps aspect ratio. Test in Task 2 (`test_decode_scales_back_to_original_pixels`).
2. **Non-image or empty upload**: `/infer` answers 400 with a JSON error and logs a red line; the server keeps running. Test in Task 5.
3. **Two faces in the photo**: the highest-score face is used, the others ignored. Test in Task 3 (`test_pipeline_picks_best_face`).
4. **Page opened before/after requests or reconnecting**: a new `/events` subscriber gets the recent history so the page is never empty after a reload. Test in Task 5 (`test_new_subscriber_gets_history`).
5. **Eye on the image border**: one eye dropped, `p_closed` = the other eye; both dropped → `NO_FACE`-style null `p_closed` with verdict `NO_FACE`. Test in Task 3.

---

### Task 1: Test photos from the Mac webcam

**Files:**
- Create: `jetson/snap.py`

**Interfaces:**
- Produces: `jetson/samples/open_*.jpg`, `jetson/samples/closed_*.jpg` (full webcam frames, BGR JPEG). Later tests skip when the folder is empty.

- [ ] **Step 1: Write `jetson/snap.py`** — opens camera `HELIO_CAMERA` (default 0), shows the preview; keys: `o` saves `open_NN.jpg`, `c` saves `closed_NN.jpg` (after a 1.5 s countdown drawn on the preview so the user can close their eyes), `q` quits. Runs on the Mac with the edge venv (Python 3.14 is fine; this file is excluded from the 3.6 syntax check).
- [ ] **Step 2: Capture** — ask the user for camera permission, then run `uv run python jetson/snap.py`; the user takes ≥ 3 open and ≥ 3 closed.
  Expected: `ls jetson/samples` lists ≥ 6 JPEGs.
- [ ] **Step 3: Commit** `jetson/snap.py` only.

### Task 2: YuNet decode + ONNX Runtime runner

**Files:**
- Create: `jetson/helio_jetson/__init__.py`, `jetson/helio_jetson/runners.py`, `jetson/helio_jetson/yunet_decode.py`
- Modify: `pyproject.toml` (`[tool.pytest.ini_options] pythonpath = [".", "jetson"]`)
- Test: `tests/test_jetson_yunet.py`, `tests/test_jetson_py36.py`

**Interfaces:**
- Produces:
  - `runners.OrtRunner(onnx_path: str)` with `.input_name: str`, `.run(feed: dict) -> dict` (output name → np.ndarray), `.name = "ONNX Runtime (CPU)"`.
  - `yunet_decode.INPUT_SIZE = 640`
  - `yunet_decode.prepare(bgr: np.ndarray) -> (blob: np.ndarray[1,3,640,640] float32, scale: float)` — resize so the longer side is 640 (`INTER_LINEAR`), pad bottom/right with zeros, BGR channel order, raw 0–255 values (YuNet takes unnormalized BGR).
  - `yunet_decode.decode(outputs: dict, scale: float, score_thr=0.7, nms_thr=0.3) -> list` of face dicts `{"box": [x, y, w, h], "right_eye": [x, y], "left_eye": [x, y], "score": float}` in original-image pixels, sorted by score descending.

Decode, per stride `s` in (8, 16, 32), with `cols = rows = 640 // s` and anchor index `i` → `r = i // cols`, `c = i % cols`:

```
score = sqrt(clip(cls,0,1) * clip(obj,0,1))
cx, cy = (c + bbox[0]) * s, (r + bbox[1]) * s
w, h   = exp(bbox[2]) * s, exp(bbox[3]) * s
x, y   = cx - w/2, cy - h/2
kp_k   = ((kps[2k] + c) * s, (kps[2k+1] + r) * s)   # k=0 right eye, k=1 left eye
```
Vectorize per stride; then `cv2.dnn.NMSBoxes`; then divide coordinates by `scale`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_jetson_yunet.py
SAMPLES = sorted(glob.glob("jetson/samples/*.jpg"))
needs_samples = pytest.mark.skipif(not SAMPLES, reason="sem fotos em jetson/samples (rode jetson/snap.py)")

def test_prepare_letterboxes_to_640():
    blob, scale = yunet_decode.prepare(np.zeros((480, 1280, 3), np.uint8))
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
    assert scale == pytest.approx(0.5)
    # padded area is zero
    assert blob[0, :, 320:, :].max() == 0

@needs_samples
@pytest.mark.parametrize("path", SAMPLES)
def test_decode_matches_opencv_facedetectoryn(path):
    # best face: box and both eye points within 2 px, score within 0.02 of cv2.FaceDetectorYN
    ...

@needs_samples
def test_decode_scales_back_to_original_pixels():
    # same photo upscaled 3x (≈ phone resolution): eye points ≈ 3x the original ones (within 6 px)
    ...

def test_decode_returns_empty_list_on_blank_image():
    ...
```

```python
# tests/test_jetson_py36.py
def test_jetson_code_is_python36():
    for path in glob.glob("jetson/**/*.py", recursive=True):
        if path.endswith("snap.py"): continue
        src = open(path).read()
        ast.parse(src, path, feature_version=(3, 7))   # 3.14's ast accepts >= 3.7 only
        for banned in ("dataclasses", "from __future__ import annotations", "breakpoint("):
            assert banned not in src, (path, banned)
    # the real 3.6 check runs on the Jetson: deploy.sh does `python3 -m compileall -q`
```

- [ ] **Step 2: Run** `uv run pytest tests/test_jetson_yunet.py tests/test_jetson_py36.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `runners.OrtRunner`, `yunet_decode.prepare`, `yunet_decode.decode` as specified.
- [ ] **Step 4: Run** the same command — Expected: PASS (sample tests run, not skipped, if Task 1 captured photos).
- [ ] **Step 5: Commit.**

### Task 3: Eyes + pipeline

**Files:**
- Create: `jetson/helio_jetson/eyes.py`, `jetson/helio_jetson/pipeline.py`
- Test: `tests/test_jetson_pipeline.py`

**Interfaces:**
- Consumes: `OrtRunner`, `yunet_decode.prepare/decode`.
- Produces:
  - `eyes.eye_boxes(face: dict, shape, scale=0.6, min_dist=12) -> (right_box, left_box)` each `(x0, y0, x1, y1)` or `None` — same rules as `src/eye_state/geometry.py`.
  - `eyes.crop_eye(gray, box, size=64) -> np.ndarray[64,64] float32`.
  - `pipeline.BadImage(Exception)`.
  - `pipeline.Pipeline(face_runner, eye_runner, backend: str)` with `.process(data: bytes) -> (result: dict, annotated_bgr: np.ndarray)`. `result` = `{"image": {"w","h"}, "face": {"box","score"} | None, "eyes": {"right": {"box","p"} | None, "left": ...}, "p_closed": float | None, "verdict": "OPEN"|"CLOSED"|"NO_FACE", "timings_ms": {"decode","face","eyes","total"}, "backend": str}`. No `id`/`received_at` — the server adds those.
  - Eye runner is called with **one batch** of the valid crops (`n×1×64×64`); `p = sigmoid(logit)`.
  - Annotated image: face box, eye boxes colored by state (green open / red closed), verdict text; drawn with OpenCV.

- [ ] **Step 1: Write failing tests** in `tests/test_jetson_pipeline.py`:
  - `test_matches_mac_pipeline` (needs samples, parametrized): `p_right`, `p_left`, `p_closed` equal `src.eye_state.EyeStatePipeline` on the same photo within `1e-3` (feed the Mac pipeline the RGB frame as uint8); verdict consistent with `> 0.5`.
  - `test_closed_samples_mostly_closed` (needs samples): ≥ 2/3 of `closed_*.jpg` give `CLOSED`, ≥ 2/3 of `open_*.jpg` give `OPEN`.
  - `test_no_face_gives_no_face_verdict`: blank 640×480 JPEG → `verdict == "NO_FACE"`, `p_closed is None`, `face is None`.
  - `test_bad_bytes_raise_bad_image`: `b"not an image"` and `b""` → `BadImage`.
  - `test_one_eye_out_of_frame_uses_other` (unit, on `eyes.eye_boxes` + a fake eye runner): a face whose right eye box leaves the frame → `eyes.right is None`, `p_closed == left p`.
  - `test_pipeline_picks_best_face`: fake face runner/decoder returning two faces → the higher-score face is reported.
  - `test_timings_present`: all four timing keys ≥ 0, `total ≥ face + eyes`.
- [ ] **Step 2: Run** `uv run pytest tests/test_jetson_pipeline.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `eyes.py` and `pipeline.py`. Decode with `cv2.imdecode(..., IMREAD_COLOR)`; `None` → `BadImage`. Apply EXIF orientation only if trivial in OpenCV 4.1.1 (`IMREAD_COLOR` already honors EXIF there) — no extra dependency.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 4: TensorRT runner, engine build and deploy (on the Jetson)

**Files:**
- Modify: `jetson/helio_jetson/runners.py` (add `TrtRunner`)
- Create: `jetson/build_engines.sh`, `jetson/deploy.sh`, `jetson/check_trt.py`

**Interfaces:**
- Produces: `runners.TrtRunner(engine_path: str)` with the same `.input_name`, `.run(feed) -> dict`, `.name = "TensorRT FP16 (GPU)"`. Uses `tensorrt` (Logger, Runtime, `deserialize_cuda_engine`, `execute_v2`) and `ctypes.CDLL("libcudart.so")` for `cudaMalloc`, `cudaMemcpy` (H2D=1, D2H=2), `cudaFree`; dynamic batch via `context.set_binding_shape`. Buffers sized for the max profile shape, allocated once.
- `build_engines.sh` (on Jetson): `/usr/src/tensorrt/bin/trtexec --onnx=model/face_detection_yunet_2023mar.onnx --saveEngine=model/yunet_fp16.engine --fp16` and `--onnx=model/eye_state.onnx --saveEngine=model/eye_state_fp16.engine --fp16 --minShapes=input:1x1x64x64 --optShapes=input:2x1x64x64 --maxShapes=input:2x1x64x64`. Skips engines that exist.
- `deploy.sh` (on Mac): `rsync`/`scp` `jetson/` (minus `samples/`, `snap.py`) and both ONNX files to `matt@192.168.55.1:~/helio-jetson/`, copies `jetson/samples/` to `~/helio-jetson/samples/` for the device check, runs `python3 -m compileall -q ~/helio-jetson` (real Python 3.6 syntax check; fail loudly) and `build_engines.sh` over SSH. Host overridable with `JETSON=user@host`.
- `check_trt.py` (on Jetson): runs `Pipeline` with `TrtRunner` on every `samples/*.jpg` and prints `p_closed` per file plus mean latency.

- [ ] **Step 1: Implement** `TrtRunner`, the two scripts and `check_trt.py`; `uv run pytest tests/test_jetson_py36.py` — Expected: PASS.
- [ ] **Step 2: Deploy** `jetson/deploy.sh` — Expected: two `.engine` files listed on the Jetson.
- [ ] **Step 3: Parity on device** — run `check_trt.py` on the Jetson and `Pipeline` with `OrtRunner` on the Mac on the same samples. Expected: every `p_closed` within **0.02**, same verdicts. Record warm latency.
- [ ] **Step 4: Commit.**

### Task 5: Vitals, event hub and server

**Files:**
- Create: `jetson/helio_jetson/vitals.py`, `jetson/helio_jetson/events.py`, `jetson/server.py`
- Test: `tests/test_jetson_vitals.py`, `tests/test_jetson_server.py`

**Interfaces:**
- Consumes: `Pipeline`, `BadImage`, runners.
- Produces:
  - `vitals.parse_tegrastats(line: str) -> dict` with keys `ram_used_mb`, `ram_total_mb`, `cpu_pct` (mean of cores, `off` cores ignored), `gpu_pct` (`GR3D_FREQ`), `temp_c` (max of reported temps except `PMIC`/`thermal`), `power_mw` (`POM_5V_IN` current, or `None`). `vitals.VitalsThread(callback, interval_ms=1000)` runs `tegrastats --interval` and calls back with the dict; does nothing (and logs once) when `tegrastats` is absent (Mac).
  - `events.EventHub(history=50)`: `.publish(kind: str, data: dict)`, `.subscribe() -> queue`, `.unsubscribe(q)`; new subscribers first receive the stored history of `result` events (most recent 50) and the latest `vitals`.
  - `server.make_server(pipeline, host="0.0.0.0", port=8080) -> (httpd, hub)`; `server.main()` parses `--onnx` (use `OrtRunner`, for the Mac) vs default TensorRT engines in `model/`, prints a startup banner, runs forever.
  - Routes as in the spec. `/infer` accepts raw body or `multipart/form-data` (field `file`; parse by hand: split the body on the boundary from `Content-Type`, take the part whose headers name `file` — the `cgi` module is gone in the Mac's Python 3.14). Adds `id` (incrementing int) and `received_at` (ISO local time) and `annotated_url`. GPU work behind a `threading.Lock`. Every log line goes to stdout **and** `hub.publish("log", {"t", "level", "text"})`; levels `info|face|eyes|verdict|error`.
  - Log lines (exact shape, ASCII only because the Jetson ssh locale may be C):
    - `#12 recv photo.jpg 1920x1080 (412 KB)`
    - `#12 face score=0.98 box=612,233,410x410 (9.1 ms)`
    - `#12 eyes R=0.93 L=0.89 (2.0 ms)`
    - `#12 -> CLOSED p_closed=0.91 total=14.2 ms`
    - errors: `#13 error: imagem invalida (400)`

- [ ] **Step 1: Write failing tests**
  - `test_parse_tegrastats_nano_line` with this real-format line, asserting ram 1534/3964, cpu ≈ mean(12,8,15,6), gpu 38, temp 41.5, power 2730:
    `RAM 1534/3964MB (lfb 412x4MB) SWAP 0/1982MB (cached 0MB) CPU [12%@1479,8%@1479,15%@1479,6%@1479] EMC_FREQ 3%@1600 GR3D_FREQ 38%@921 APE 25 PLL@33.5C CPU@36C PMIC@50C GPU@34.5C AO@41.5C thermal@35.25C POM_5V_IN 2730/2650 POM_5V_GPU 120/110 POM_5V_CPU 640/600`
  - `test_parse_tegrastats_with_offline_cores`: `CPU [10%@1479,off,off,20%@1479]` → `cpu_pct == 15`.
  - Server tests (start `make_server` on port 0 with an `OrtRunner` pipeline in a thread):
    - `test_infer_raw_body_returns_json` (needs samples): 200, `verdict` in the three values, `id == 1`, `annotated_url` fetches a JPEG (starts with `b"\xff\xd8"`).
    - `test_infer_multipart_upload` (needs samples): same result as raw body for the same file.
    - `test_infer_rejects_non_image`: body `b"hello"` → 400, JSON `{"error": ...}`; a following valid request still returns 200.
    - `test_infer_rejects_over_10mb`: 413.
    - `test_events_stream_receives_result_and_log`: open `/events`, post a request, read until a `event: result` and an `event: log` arrive (timeout 5 s).
    - `test_new_subscriber_gets_history`: post 2 requests, then open `/events` → first two `result` events are ids 1 and 2.
- [ ] **Step 2: Run** `uv run pytest tests/test_jetson_vitals.py tests/test_jetson_server.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `vitals.py`, `events.py`, `server.py` (SSE: `Content-Type: text/event-stream`, `event: <kind>\ndata: <json>\n\n`, a `: ping` comment every 15 s; server class uses `socketserver.ThreadingMixIn` with `daemon_threads = True`).
- [ ] **Step 4: Run** — Expected: PASS; also `tests/test_jetson_py36.py` PASS.
- [ ] **Step 5: Commit.**

### Task 6: The live page

**Files:**
- Create: `jetson/static/index.html`

**Interfaces:**
- Consumes: `/events` (`result`, `log`, `vitals`), `POST /infer`, `/annotated/<id>.jpg`, `/health`.

- [ ] **Step 1: Build the page** per the spec layout: dark theme, large type for a projector; header with host, model, power mode and live vitals (GPU %, CPU %, RAM, temp, power); a large "latest result" panel (annotated image, verdict `OLHOS ABERTOS` / `OLHOS FECHADOS` / `NENHUM ROSTO`, `p_closed` gauge with the 0.5 threshold marked, right/left values, timing bar split face/eyes/other, backend badge); history column of small cards (keep 12); terminal panel at the bottom with colored lines by level, prompt-style header `matt@helio-jetson: ~/helio-jetson$ python3 server.py`, auto-scroll; full-page drag-and-drop plus an "enviar foto" button; "desconectado — reconectando…" banner when the EventSource errors. All CSS/JS inline, system fonts only.
- [ ] **Step 2: Check locally** — `uv run python jetson/server.py --onnx` on the Mac, open `http://localhost:8080`, drop each sample, and send one with `curl --data-binary @jetson/samples/open_01.jpg -H 'Content-Type: image/jpeg' localhost:8080/infer`. Expected: both requests appear as cards and terminal lines; reload keeps the history; no console errors.
- [ ] **Step 3: Commit.**

### Task 7: send.sh, docs and on-device run

**Files:**
- Create: `jetson/send.sh`, `jetson/README.md`
- Modify: `README.md` (short section pointing to `jetson/README.md`; fill the Jetson Nano row of the benchmark table with the measured TensorRT latency, labeled as TensorRT FP16)

- [ ] **Step 1: `send.sh <file>`** posts the file to `${JETSON_URL:-http://192.168.55.1:8080}/infer` with the right content type and pretty-prints the JSON (`python3 -m json.tool`).
- [ ] **Step 2: `jetson/README.md`** (Portuguese): what it is, `deploy.sh`, starting the server over SSH, opening the page, `send.sh`, the demo checklist (barrel power supply, USB cable, Jetson and Mac both offline OK).
- [ ] **Step 3: End-to-end on the Jetson** — `deploy.sh`; start `python3 server.py` over SSH; from the Mac open the page and send every sample with `send.sh` and by drag-and-drop. Expected: cards and terminal lines appear within 1 s; `backend` is `TensorRT FP16 (GPU)`; warm `total` < 150 ms; vitals update every second.
- [ ] **Step 4: Run the whole Mac suite** `uv run pytest` — Expected: all PASS.
- [ ] **Step 5: Commit and push the branch.**
