"""Fakes para os testes de helio_jetson: saídas do YuNet montadas à mão e runners falsos."""
import cv2
import numpy as np


def empty_yunet_outputs():
    out = {}
    for s in (8, 16, 32):
        n = (640 // s) ** 2
        out["cls_%d" % s] = np.zeros((1, n, 1), np.float32)
        out["obj_%d" % s] = np.zeros((1, n, 1), np.float32)
        out["bbox_%d" % s] = np.zeros((1, n, 4), np.float32)
        out["kps_%d" % s] = np.zeros((1, n, 10), np.float32)
    return out


def put_face(out, stride, row, col, score, size_cells, right_eye_cells, left_eye_cells):
    """Uma detecção na âncora (row, col): caixa de size_cells x size_cells passos centrada nela,
    olhos com deslocamento (dx, dy) em passos a partir da âncora."""
    i = row * (640 // stride) + col
    out["cls_%d" % stride][0, i, 0] = score * score
    out["obj_%d" % stride][0, i, 0] = 1.0
    out["bbox_%d" % stride][0, i] = [0, 0, np.log(size_cells), np.log(size_cells)]
    out["kps_%d" % stride][0, i, :4] = list(right_eye_cells) + list(left_eye_cells)


class FakeRunner(object):
    name = "fake"
    input_name = "input"

    def __init__(self, outputs_fn):
        self._fn = outputs_fn
        self.calls = []

    def run(self, feed):
        x = feed[self.input_name]
        self.calls.append(x.shape)
        return self._fn(x)


def eye_runner_with_logit(logit):
    return FakeRunner(lambda x: {"logit": np.full((x.shape[0], 1), logit, np.float32)})


def exif_rotated_jpeg(bgr_upright):
    """JPEG as a phone stores a portrait shot: pixels rotated 90° CCW plus EXIF Orientation=6."""
    import struct

    ok, buf = cv2.imencode(".jpg", cv2.rotate(bgr_upright, cv2.ROTATE_90_COUNTERCLOCKWISE))
    assert ok
    tiff = (b"MM\x00\x2a\x00\x00\x00\x08" + b"\x00\x01" +
            b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00" + b"\x00\x00\x00\x00")
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    data = buf.tobytes()
    return data[:2] + app1 + data[2:]


def jpeg_bytes(h=480, w=640, value=0):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()
