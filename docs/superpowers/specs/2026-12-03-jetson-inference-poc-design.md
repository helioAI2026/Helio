# Jetson inference PoC with live visualization — design

Date: 2026-12-03
Status: approved by the user (2026-12-03)

## Intent and why

Show, in a presentation, that Helio's drowsiness model runs **on the Jetson Nano itself**.
The presenter sends a single photo of a person to the Jetson; the Jetson finds the face and eyes,
classifies each eye as open/closed on its GPU and returns the result. The audience watches the
Jetson's work as it happens: its terminal output, made beautiful rather than raw lines.

This is a proof of concept for a demo, not the in-cab product.

## Goals

1. **Inference service on the Jetson**: send one image file (JPEG/PNG), get back JSON with
   face box, eye boxes, `p_right`, `p_left`, `p_closed`, the verdict (`OPEN` / `CLOSED` /
   `NO_FACE`) and per-step timings.
2. **Full chain on the Jetson GPU**: YuNet face + eye landmarks → eye crops →
   `eye_state.onnx`, both models running as **TensorRT** engines.
3. **Live visualization page served by the Jetson**: each request appears as a card (the image
   with face/eye boxes drawn, verdict, `p_closed` gauge, timings, backend), a header with the
   Jetson's vitals (GPU load, CPU, RAM, temperature, power mode), and a terminal-style panel
   with the same log lines the server prints, styled.
4. **Two ways to send a file**: drag-and-drop / file picker on the page, and `curl` (or a tiny
   `send.sh`) from the Mac.

## Non-goals

- Video or webcam streaming, PERCLOS, NORMAL/AVISO/ALERTA scoring, alarm, MQTT/AWS.
- Running as a service at boot (systemd), authentication, HTTPS, multi-user.
- INT8 calibration or model changes.
- Changing the existing Mac runtime (`src/`, `main.py`) or the training project.

## Anti-goals (a failure even if it "works")

- Anything on the page that is simulated or pre-recorded: every card, number and log line must
  come from the Jetson processing the file that was just sent.
- A demo that needs internet on the Jetson or on the Mac at show time (no CDNs, no downloads,
  no `pip install` on the Jetson).
- Results that differ from the Mac pipeline on the same photo (beyond float noise), because
  then the Jetson isn't running "Helio's model".

## Constraints (verified on the device, 2026-12-03)

- Jetson Nano, eMMC module, JetPack 4.6.1 / L4T R32.7.1, hostname `helio-jetson`, user `matt`.
  Reached from the Mac over the micro-USB cable at `192.168.55.1` (SSH works). **No internet.**
- **Python 3.6.9**, **numpy 1.13.3**, **OpenCV 4.1.1** (no `cv2.FaceDetectorYN`),
  **TensorRT 8.2.1** Python bindings and `trtexec`. **No** `onnxruntime`, `pycuda`, `pip`,
  `flask`.
- Models (in `model/`, already on the Mac):
  - `face_detection_yunet_2023mar.onnx`: opset 11, fixed input `1×3×640×640` float, outputs
    `cls_{8,16,32}`, `obj_{8,16,32}`, `bbox_{8,16,32}`, `kps_{8,16,32}`; ops
    Conv/Relu/MaxPool/Resize/Reshape/Transpose/Sigmoid/Add — TensorRT-friendly.
  - `eye_state.onnx`: opset 13, input `n×1×64×64` gray in [0,1], output `logit n×1`.
- Pre/post-processing must match the Mac pipeline (`src/eye_state/`): crop side =
  `EYE_CROP_SCALE (0.6) × inter-eye distance`, crops that leave the frame are dropped, faces with
  inter-eye distance < 12 px are ignored, `INTER_AREA` resize to 64×64, `/255`,
  `p_closed = mean` of valid eyes, closed when `p_closed > 0.5`.
- Python 3.6 syntax only in Jetson code (no dataclasses, no `X | None`, no walrus).
- Power supply is marginal (over-current alarms seen); keep the load modest.

## Approaches considered

- **A. Everything on the Jetson (chosen by the user).** Standard-library HTTP server on the
  Jetson does inference with the installed TensorRT and serves the visualization page with a
  live event stream. No installs; real GPU numbers; the story is "it all happens on the Jetson".
  Cost: YuNet output decoding written by hand (old OpenCV) and CUDA memory handled through
  `ctypes` on `libcudart` (no `pycuda`).
- **B. Install ONNX Runtime on the Jetson via the Mac.** Simpler inference code, but an offline
  install of `pip`, the wheel and a newer numpy is fragile and still needs hand-written YuNet
  decoding. Rejected: the kind of setup that breaks on stage.
- **C. Jetson does inference only, the Mac serves the page.** Richer page possible, but two
  processes on two machines and the "terminal" shown wouldn't really be the Jetson's. Rejected.

## Design

### Code layout (new `jetson/` directory in `edge/`)

| File | Role |
|------|------|
| `jetson/helio_jetson/yunet_decode.py` | Pure numpy: letterbox 640×640 input prep, prior grid, decode of the 12 YuNet outputs (score = √(cls·obj), box and 5 landmarks per stride, as in OpenCV's `FaceDetectorYN`), NMS, mapping back to image pixels. |
| `jetson/helio_jetson/eyes.py` | Eye boxes, crops and `p_closed`, ported from `src/eye_state/geometry.py`/`pipeline.py` in 3.6 syntax. |
| `jetson/helio_jetson/runners.py` | Backend interface `run(name, inputs) -> outputs`. `TrtRunner` (TensorRT engine + `ctypes` cudart: malloc, memcpy, stream) and `OrtRunner` (onnxruntime, Mac only, used by tests and for local runs). |
| `jetson/helio_jetson/pipeline.py` | image bytes → decode → YuNet → eyes → classifier → result dict with timings per step. |
| `jetson/helio_jetson/vitals.py` | Runs `tegrastats` (1 s interval) and parses GPU load (`GR3D_FREQ`), CPU, RAM, temperatures, power; plus `nvpmodel` mode at start. |
| `jetson/server.py` | `http.server` + `socketserver.ThreadingMixIn`. Routes below. Prints each log line to stdout **and** pushes it to the page. |
| `jetson/static/index.html` | The page: plain HTML/CSS/JS in one file, no external resources. |
| `jetson/build_engines.sh` | On the Jetson: `trtexec --onnx=… --saveEngine=… --fp16` for both models (eye model with an optimization profile for batch 1–2). Run once. |
| `jetson/deploy.sh` | On the Mac: copies `jetson/` and the two ONNX models to `~/helio-jetson/` over SSH, builds engines if missing, and prints the start command. |
| `jetson/send.sh` | On the Mac: `send.sh photo.jpg` → posts the file, pretty-prints the JSON. |
| `tests/test_jetson_*.py` | Run on the Mac with `OrtRunner`. |

### HTTP interface (port 8080)

- `POST /infer` — body is the raw image bytes (`Content-Type: image/jpeg|png`), or a
  `multipart/form-data` upload from the page. Max 10 MB. Returns JSON:
  `{id, received_at, image: {w, h}, face: {box, score} | null, eyes: {right: {box, p} | null,
  left: …}, p_closed, verdict, timings_ms: {decode, face, eyes, total}, backend: "TensorRT FP16 (GPU)"}`.
  Requests are processed one at a time (a lock around the GPU).
- `GET /events` — Server-Sent Events stream: `result` (the JSON above plus a URL to the
  annotated image), `log` (one terminal line), `vitals` (once per second).
- `GET /annotated/<id>.jpg` — the image with face box, eye boxes and verdict drawn
  (OpenCV), kept in memory for the last 50 requests.
- `GET /` — the page. `GET /health` — `ok` plus backend name.

### The page

Dark, presentation-friendly, readable from the back of a room (large type, high contrast),
in Portuguese like the rest of the project. Layout:

```
┌ helio-jetson · Jetson Nano · MAXN · GPU 38% · CPU 22% · RAM 1.1/3.9 GB · 41°C ┐
│ ┌──────────── latest result (large) ────────────┐ ┌ history ─────────────┐ │
│ │ [annotated photo]   OLHOS FECHADOS            │ │ #11 ABERTOS  0.07    │ │
│ │                     p_closed ███████▉ 0.91    │ │ #10 SEM ROSTO        │ │
│ │                     dir 0.93 · esq 0.89       │ │ …                    │ │
│ │  rosto 9 ms · olhos 2 ms · total 14 ms · GPU  │ └──────────────────────┘ │
│ └───────────────────────────────────────────────┘                          │
├ terminal — matt@helio-jetson ───────────────────────────────────────────────┤
│ 15:42:07  #12  recv photo.jpg 640×480 · face 0.98 · R 0.93 L 0.89 → CLOSED │
└───────────────────────────────────────────────────────────────────────────┘
```

Drop zone: dropping a file anywhere on the page (or clicking "enviar foto") posts it to
`/infer`. A card animates in when the `result` event arrives, whether the file came from the page
or from `curl`. Terminal lines are colored by kind (receive, face, eyes, verdict, error) with
timestamps; vitals show as small live gauges. If the event stream drops, the page shows
"desconectado" and reconnects.

### Running it

```bash
# Mac, once
jetson/deploy.sh                       # copy + build engines on the Jetson (a few minutes)
# Jetson (via ssh), for the demo
cd ~/helio-jetson && python3 server.py # terminal shows the raw log too
# Mac
open http://192.168.55.1:8080
jetson/send.sh ~/Desktop/driver.jpg
```

### Testing

- On the Mac with `OrtRunner`:
  - YuNet decode parity: on test photos, faces/landmarks from `yunet_decode` match
    `cv2.FaceDetectorYN` (box and eye points within 2 px, score within 0.02).
  - Eye results parity: `p_right`, `p_left`, `p_closed` match `src/eye_state.EyeStatePipeline`
    on the same photos within 1e-3.
  - Pipeline edge cases: no face, one eye out of frame, tiny face, non-image upload (400).
  - Server: `/infer` round trip and that an event reaches `/events` subscribers.
  - Python 3.6 syntax check of everything under `jetson/` (`ast.parse` with
    `feature_version=(3, 6)`).
- On the Jetson: TensorRT outputs vs. the Mac's ONNX Runtime outputs on the same photo
  (`p_closed` within 0.02 for FP16), and the README benchmark row gets filled with real latency.
- Test photos (decided by the user): captured from the Mac's webcam with a small script,
  `jetson/snap.py` (eyes open / eyes closed, a few each), saved to `jetson/samples/` and
  **not committed** (they are photos of the user). Tests that need them skip when absent.

## Success criteria

- `send.sh photo.jpg` returns the JSON in under ~150 ms (warm) for a 1080p photo, with
  `backend` reporting TensorRT on GPU.
- The page shows the new card within 1 s of the request, also for requests sent with `curl`.
- Verdicts and probabilities match the Mac pipeline (criteria above).
- Works with the Jetson and Mac both offline (only the USB cable between them).
- Mac test suite passes; existing tests unaffected.

## Decided

- By the user: approach A; test photos taken with the Mac webcam; single files (not a stream); the visualization is the Jetson's
  terminal output made beautiful.
- Claude's calls (overridable): input is a whole photo (full chain, not eye crops); TensorRT FP16
  engines; port 8080; Server-Sent Events for live updates; page in Portuguese; code in
  `edge/jetson/`; manual start over SSH (no systemd).

## Left to the builder

- Exact YuNet decode details (letterbox vs. plain resize, NMS implementation), checked against the
  parity test.
- `ctypes` binding details for `libcudart`, engine binding handling for TensorRT 8.2.
- Visual styling, animations and exact log line wording within the layout above.
- How many history cards to keep on the page.
