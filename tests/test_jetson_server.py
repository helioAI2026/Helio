import glob
import http.client
import json
import threading
import time

import pytest

from helio_jetson.pipeline import Pipeline
from helio_jetson.runners import OrtRunner
from server import make_server
from tests.jetson_fakes import jpeg_bytes

YUNET = "model/face_detection_yunet_2023mar.onnx"
EYE = "model/eye_state.onnx"
SAMPLES = sorted(glob.glob("jetson/samples/*.jpg"))
needs_samples = pytest.mark.skipif(not SAMPLES, reason="sem fotos em jetson/samples (rode jetson/snap.py)")


@pytest.fixture
def server():
    pipeline = Pipeline(OrtRunner(YUNET), OrtRunner(EYE), "ONNX Runtime (CPU)")
    httpd, hub = make_server(pipeline, host="127.0.0.1", port=0, vitals=False)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, resp.getheader("Content-Type"), data


def post_image(port, data, ctype="image/jpeg"):
    status, _, body = request(port, "POST", "/infer", data, {"Content-Type": ctype})
    return status, json.loads(body)


def multipart(data, filename="foto.jpg"):
    boundary = "----helio123"
    body = (("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
             "Content-Type: image/jpeg\r\n\r\n" % (boundary, filename)).encode() + data +
            ("\r\n--%s--\r\n" % boundary).encode())
    return body, "multipart/form-data; boundary=%s" % boundary


def read_events(port, want, timeout=5.0, after=None):
    """Abre /events e devolve a lista de (evento, dados) até ter `want` eventos de cada tipo pedido."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", "/events")
    resp = conn.getresponse()
    assert resp.status == 200 and resp.getheader("Content-Type").startswith("text/event-stream")
    if after:
        threading.Timer(0.2, after).start()
    events, kind, deadline = [], None, time.time() + timeout
    while time.time() < deadline:
        line = resp.fp.readline().decode().rstrip("\n")
        if line.startswith("event: "):
            kind = line[7:]
        elif line.startswith("data: "):
            events.append((kind, json.loads(line[6:])))
        if all(sum(k == w for k, _ in events) >= n for w, n in want.items()):
            break
    conn.close()
    return events


def test_health(server):
    status, _, body = request(server, "GET", "/health")
    assert status == 200 and json.loads(body)["backend"] == "ONNX Runtime (CPU)"


def test_page_is_served(server):
    status, ctype, body = request(server, "GET", "/")
    assert status == 200 and ctype.startswith("text/html") and b"<html" in body.lower()


def test_infer_raw_body_returns_json(server):
    status, res = post_image(server, SAMPLES[0] and open(SAMPLES[0], "rb").read() if SAMPLES else jpeg_bytes())
    assert status == 200
    assert res["verdict"] in ("OPEN", "CLOSED", "NO_FACE")
    assert res["id"] == 1 and "received_at" in res
    status, ctype, img = request(server, "GET", res["annotated_url"])
    assert status == 200 and ctype == "image/jpeg" and img[:2] == b"\xff\xd8"


@needs_samples
def test_infer_multipart_upload_matches_raw(server):
    data = open(SAMPLES[0], "rb").read()
    _, raw = post_image(server, data)
    body, ctype = multipart(data)
    status, up = post_image(server, body, ctype)
    assert status == 200 and up["p_closed"] == pytest.approx(raw["p_closed"])


def test_infer_rejects_non_image(server):
    status, res = post_image(server, b"hello")
    assert status == 400 and "error" in res
    status, res = post_image(server, jpeg_bytes())
    assert status == 200


def test_infer_rejects_over_10mb(server):
    status, res = post_image(server, b"\0" * (10 * 1024 * 1024 + 1))
    assert status == 413 and "error" in res


def test_unknown_annotated_id_is_404(server):
    status, _, _ = request(server, "GET", "/annotated/999.jpg")
    assert status == 404


def test_events_stream_receives_result_and_log(server):
    events = read_events(server, {"result": 1, "log": 1}, after=lambda: post_image(server, jpeg_bytes()))
    kinds = [k for k, _ in events]
    assert "result" in kinds and "log" in kinds
    result = [d for k, d in events if k == "result"][0]
    assert result["verdict"] == "NO_FACE" and result["annotated_url"].startswith("/annotated/")
    log = [d for k, d in events if k == "log"][0]
    assert set(log) >= {"t", "level", "text"}


def test_new_subscriber_gets_history(server):
    post_image(server, jpeg_bytes())
    post_image(server, jpeg_bytes())
    events = read_events(server, {"result": 2})
    assert [d["id"] for k, d in events if k == "result"][:2] == [1, 2]


def test_send_sh_posts_file_with_its_name(server, tmp_path):
    import os
    import subprocess

    photo = tmp_path / "foto 1.jpg"
    photo.write_bytes(jpeg_bytes())
    env = dict(os.environ, JETSON_URL="http://127.0.0.1:%d" % server)
    out = subprocess.run(["jetson/send.sh", str(photo)], env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    assert res["filename"] == "foto 1.jpg"
    assert res["verdict"] == "NO_FACE"


def test_unexpected_pipeline_error_returns_500_without_traceback(capfd):
    from tests.jetson_fakes import FakeRunner

    calls = {"n": 0}

    def flaky(_):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("execute_v2 falhou")
        return OrtRunner(YUNET).run({"input": _})

    pipeline = Pipeline(FakeRunner(flaky), OrtRunner(EYE), "fake")
    httpd, _ = make_server(pipeline, host="127.0.0.1", port=0, vitals=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        status, res = post_image(port, jpeg_bytes())
        assert status == 500 and "execute_v2" in res["error"]
        status, res = post_image(port, jpeg_bytes())
        assert status == 200 and res["verdict"] == "NO_FACE"
    finally:
        httpd.shutdown()
        httpd.server_close()
    captured = capfd.readouterr()
    assert "Traceback" not in captured.err
    assert "error: erro interno: execute_v2 falhou (500)" in captured.out


def test_client_reset_prints_no_traceback(server, capfd):
    import socket
    import struct

    s = socket.create_connection(("127.0.0.1", server))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))   # close -> RST
    s.close()
    time.sleep(0.3)
    assert "Traceback" not in capfd.readouterr().err


def test_log_lines_are_ascii_and_shaped(server, capsys):
    post_image(server, jpeg_bytes())
    post_image(server, b"junk")
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "#1 recv" in out and "-> NO_FACE" in out and "#2 error" in out
