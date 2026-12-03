"""Servidor de inferência do Helio na Jetson Nano (Python 3.6, só biblioteca padrão + numpy/cv2/tensorrt).

    python3 server.py                 # Jetson: engines TensorRT em model/
    python server.py --onnx           # Mac: ONNX Runtime na CPU (para testar)

Rotas: POST /infer (foto crua ou multipart), GET /events (SSE), GET /annotated/<id>.jpg, GET /health, GET /.
"""
import argparse
import collections
import datetime
import json
import os
import re
import socket
import sys
import threading
import time

try:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn
except ImportError:  # pragma: no cover
    raise SystemExit("Python 3 necessario")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402

from helio_jetson import runners  # noqa: E402
from helio_jetson.events import EventHub  # noqa: E402
from helio_jetson.pipeline import BadImage, Pipeline  # noqa: E402
from helio_jetson.vitals import VitalsThread, power_mode  # noqa: E402

MAX_UPLOAD = 10 * 1024 * 1024
KEEP_ANNOTATED = 50
STATIC = os.path.join(HERE, "static")


def _ascii(text):
    return text.encode("ascii", "replace").decode("ascii")


def _now():
    return datetime.datetime.now()


def _device_model():
    try:
        with open("/proc/device-tree/model") as f:
            return f.read().strip("\0 \n")
    except (IOError, OSError):
        return None


class _App(object):
    """Estado compartilhado entre as requisições."""

    def __init__(self, pipeline, hub):
        self.pipeline = pipeline
        self.hub = hub
        self.gpu_lock = threading.Lock()
        self.id_lock = threading.Lock()
        self.next_id = 0
        self.annotated = collections.OrderedDict()
        self.info = {"host": socket.gethostname(), "device": _device_model(), "power_mode": power_mode(),
                     "backend": pipeline.backend, "model": "YuNet + eye_state"}

    def log(self, level, text):
        stamp = _now().strftime("%H:%M:%S")
        text = _ascii(text)
        print("[%s] %s" % (stamp, text))
        sys.stdout.flush()
        self.hub.publish("log", {"t": stamp, "level": level, "text": text})

    def new_id(self):
        with self.id_lock:
            self.next_id += 1
            return self.next_id

    def infer(self, data, filename):
        rid = self.new_id()
        received = _now()
        try:
            with self.gpu_lock:
                result, annotated = self.pipeline.process(data)
        except BadImage as e:
            self.log("error", "#%d error: %s (400)" % (rid, e))
            return 400, {"error": str(e), "id": rid}
        except Exception as e:  # GPU/CUDA, OpenCV...: responde e segue de pé, sem traceback no terminal
            self.log("error", "#%d error: erro interno: %s (500)" % (rid, e))
            return 500, {"error": "erro interno: %s" % e, "id": rid}
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.annotated[rid] = jpg.tobytes()
        while len(self.annotated) > KEEP_ANNOTATED:
            self.annotated.popitem(last=False)

        result.update({"id": rid, "received_at": received.isoformat(timespec="seconds"),
                       "filename": filename, "annotated_url": "/annotated/%d.jpg" % rid})
        self._log_result(rid, filename, len(data), result)
        self.hub.publish("result", result)
        return 200, result

    def _log_result(self, rid, filename, size, r):
        t = r["timings_ms"]
        self.log("info", "#%d recv %s %dx%d (%d KB)" % (rid, filename, r["image"]["w"], r["image"]["h"],
                                                        int(round(size / 1024.0))))
        if r["face"] is None:
            self.log("face", "#%d face none (%.1f ms)" % (rid, t["face"]))
        else:
            x, y, w, h = [int(round(v)) for v in r["face"]["box"]]
            self.log("face", "#%d face score=%.2f box=%d,%d,%dx%d (%.1f ms)" % (rid, r["face"]["score"], x, y, w, h,
                                                                                 t["face"]))
            fmt = lambda e: "-" if e is None else "%.2f" % e["p"]  # noqa: E731
            self.log("eyes", "#%d eyes R=%s L=%s (%.1f ms)" % (rid, fmt(r["eyes"]["right"]), fmt(r["eyes"]["left"]),
                                                               t["eyes"]))
        tail = "" if r["p_closed"] is None else " p_closed=%.2f" % r["p_closed"]
        self.log("verdict", "#%d -> %s%s total=%.1f ms" % (rid, r["verdict"], tail, t["total"]))


def _parse_multipart(body, content_type):
    """(bytes, filename) do campo 'file' de um multipart/form-data, ou (None, None)."""
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not m:
        return None, None
    boundary = b"--" + m.group(1).encode("latin-1")
    for part in body.split(boundary):
        head, sep, content = part.partition(b"\r\n\r\n")
        if not sep or b'name="file"' not in head:
            continue
        fn = re.search(br'filename="([^"]*)"', head)
        if content.endswith(b"\r\n"):
            content = content[:-2]
        return content, (fn.group(1).decode("utf-8", "replace") if fn else "upload")
    return None, None


class Handler(BaseHTTPRequestHandler):
    server_version = "HelioJetson/1.0"
    app = None  # definido em make_server

    def log_message(self, fmt, *args):  # silencia o log padrão do http.server
        pass

    def _send(self, status, body, ctype, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(STATIC, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/health":
            info = dict(self.app.info)
            info["status"] = "ok"
            self._json(200, info)
        elif path == "/events":
            self._events()
        else:
            m = re.match(r"^/annotated/(\d+)\.jpg$", path)
            jpg = self.app.annotated.get(int(m.group(1))) if m else None
            if jpg is None:
                self._json(404, {"error": "nao encontrado"})
            else:
                self._send(200, jpg, "image/jpeg")

    def do_POST(self):
        if self.path.split("?")[0] != "/infer":
            self._json(404, {"error": "nao encontrado"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            self._drain(length)
            rid = self.app.new_id()
            self.app.log("error", "#%d error: arquivo maior que 10 MB (413)" % rid)
            self._json(413, {"error": "arquivo maior que 10 MB", "id": rid})
            return
        body = self.rfile.read(length) if length else b""
        ctype = self.headers.get("Content-Type") or ""
        filename = self.headers.get("X-Filename") or "foto"
        if ctype.startswith("multipart/form-data"):
            body, filename = _parse_multipart(body, ctype)
            body = body or b""
        status, obj = self.app.infer(body, os.path.basename(filename or "foto"))
        self._json(status, obj)

    def _drain(self, length):
        left = length
        while left > 0:
            chunk = self.rfile.read(min(left, 1 << 16))
            if not chunk:
                break
            left -= len(chunk)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = self.app.hub.subscribe()
        try:
            self.wfile.write(("event: hello\ndata: %s\n\n" % json.dumps(self.app.info)).encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    kind, data = q.get(timeout=15)
                    msg = "event: %s\ndata: %s\n\n" % (kind, json.dumps(data))
                except Exception:  # queue.Empty: mantém a conexão viva
                    msg = ": ping\n\n"
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.app.hub.unsubscribe(q)


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        # navegador que fecha a conexão não é erro: não suja o terminal com traceback
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        HTTPServer.handle_error(self, request, client_address)


def make_server(pipeline, host="0.0.0.0", port=8080, vitals=True):
    """-> (httpd, hub). vitals=False desliga o tegrastats (testes)."""
    hub = EventHub(history=KEEP_ANNOTATED)
    app = _App(pipeline, hub)
    handler = type("BoundHandler", (Handler,), {"app": app})
    httpd = _Server((host, port), handler)
    httpd.app = app
    if vitals:
        VitalsThread(lambda v: hub.publish("vitals", v), log=lambda t: app.log("info", t)).start()
    return httpd, hub


def build_pipeline(onnx):
    model = os.path.join(HERE, "model")
    if not os.path.isdir(model):
        model = os.path.join(HERE, "..", "model")
    if onnx:
        return Pipeline(runners.OrtRunner(os.path.join(model, "face_detection_yunet_2023mar.onnx")),
                        runners.OrtRunner(os.path.join(model, "eye_state.onnx")), runners.OrtRunner.name)
    return Pipeline(runners.TrtRunner(os.path.join(model, "yunet_fp16.engine")),
                    runners.TrtRunner(os.path.join(model, "eye_state_fp16.engine")), runners.TrtRunner.name)


def main():
    ap = argparse.ArgumentParser(description="Servidor de inferencia do Helio")
    ap.add_argument("--onnx", action="store_true", help="ONNX Runtime na CPU (Mac) em vez de TensorRT")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()

    t0 = time.time()
    pipeline = build_pipeline(a.onnx)
    httpd, hub = make_server(pipeline, a.host, a.port)
    app = httpd.app
    app.log("info", "Helio edge :: %s :: %s" % (app.info["host"], app.info["device"] or "sem device-tree"))
    app.log("info", "backend %s :: modelos carregados em %.1f s" % (pipeline.backend, time.time() - t0))
    if app.info["power_mode"]:
        app.log("info", "modo de energia %s" % app.info["power_mode"])
    app.log("info", "ouvindo em http://%s:%d  (POST /infer, pagina em /)" % (a.host, a.port))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        app.log("info", "encerrando")


if __name__ == "__main__":
    main()
