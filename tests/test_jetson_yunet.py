import glob

import cv2
import numpy as np
import pytest

from helio_jetson import yunet_decode
from helio_jetson.runners import OrtRunner

YUNET = "model/face_detection_yunet_2023mar.onnx"
SAMPLES = sorted(glob.glob("jetson/samples/*.jpg"))
needs_samples = pytest.mark.skipif(not SAMPLES, reason="sem fotos em jetson/samples (rode jetson/snap.py)")


def _empty_outputs():
    out = {}
    for s in (8, 16, 32):
        n = (640 // s) ** 2
        out["cls_%d" % s] = np.zeros((1, n, 1), np.float32)
        out["obj_%d" % s] = np.zeros((1, n, 1), np.float32)
        out["bbox_%d" % s] = np.zeros((1, n, 4), np.float32)
        out["kps_%d" % s] = np.zeros((1, n, 10), np.float32)
    return out


def _cv_best_face(bgr):
    h, w = bgr.shape[:2]
    det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), 0.7, 0.3, 5000)
    _, faces = det.detect(bgr)
    assert faces is not None and len(faces), "OpenCV não achou rosto na amostra"
    return faces[int(np.argmax(faces[:, -1]))]


def _our_faces(bgr):
    blob, scale = yunet_decode.prepare(bgr)
    runner = OrtRunner(YUNET)
    return yunet_decode.decode(runner.run({runner.input_name: blob}), scale)


def test_prepare_letterboxes_to_640():
    blob, scale = yunet_decode.prepare(np.full((480, 1280, 3), 7, np.uint8))
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
    assert scale == pytest.approx(0.5)
    assert blob[0, :, :240, :].min() == 7      # image area keeps raw 0-255 values
    assert blob[0, :, 240:, :].max() == 0      # padded area is zero


def test_decode_single_anchor_math():
    out = _empty_outputs()
    s, cols = 16, 40
    i = 5 * cols + 7                            # row 5, col 7
    out["cls_16"][0, i, 0] = 0.81
    out["obj_16"][0, i, 0] = 1.0
    out["bbox_16"][0, i] = [0.5, 0.25, np.log(4.0), np.log(6.0)]
    out["kps_16"][0, i, :4] = [0.1, 0.2, 1.0, -0.5]
    faces = yunet_decode.decode(out, scale=0.5)
    assert len(faces) == 1
    f = faces[0]
    assert f["score"] == pytest.approx(0.9)
    cx, cy, w, h = (7 + 0.5) * s, (5 + 0.25) * s, 4 * s, 6 * s
    np.testing.assert_allclose(f["box"], np.array([cx - w / 2, cy - h / 2, w, h]) / 0.5, atol=1e-3)
    np.testing.assert_allclose(f["right_eye"], np.array([(0.1 + 7) * s, (0.2 + 5) * s]) / 0.5, atol=1e-3)
    np.testing.assert_allclose(f["left_eye"], np.array([(1.0 + 7) * s, (-0.5 + 5) * s]) / 0.5, atol=1e-3)


def test_decode_drops_low_scores_and_overlaps():
    out = _empty_outputs()
    for i, cls in ((100, 0.9), (101, 0.8), (3000, 0.3)):   # 100 & 101 overlap at stride 8; 3000 below 0.7
        out["cls_8"][0, i, 0] = cls
        out["obj_8"][0, i, 0] = 1.0
        out["bbox_8"][0, i] = [0, 0, np.log(8.0), np.log(8.0)]
    faces = yunet_decode.decode(out, scale=1.0)
    assert len(faces) == 1 and faces[0]["score"] == pytest.approx(np.sqrt(0.9))


def test_decode_returns_empty_list_on_blank_image():
    assert _our_faces(np.zeros((480, 640, 3), np.uint8)) == []


@needs_samples
@pytest.mark.parametrize("path", SAMPLES)
def test_decode_matches_opencv_facedetectoryn(path):
    # Same pixels on both sides: at 640 px wide our fixed 640x640 input and OpenCV's input match.
    # On the full-size photo OpenCV runs YuNet at full resolution, so landmarks differ by a few px.
    bgr = cv2.imread(path)
    bgr = cv2.resize(bgr, (640, int(round(bgr.shape[0] * 640.0 / bgr.shape[1]))), interpolation=cv2.INTER_LINEAR)
    ref = _cv_best_face(bgr)
    faces = _our_faces(bgr)
    assert faces, "nenhum rosto"
    f = faces[0]
    np.testing.assert_allclose(f["box"], ref[0:4], atol=2.0)
    np.testing.assert_allclose(f["right_eye"], ref[4:6], atol=2.0)
    np.testing.assert_allclose(f["left_eye"], ref[6:8], atol=2.0)
    assert f["score"] == pytest.approx(float(ref[-1]), abs=0.02)


@needs_samples
def test_decode_scales_back_to_original_pixels():
    bgr = cv2.imread(SAMPLES[0])
    big = cv2.resize(bgr, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
    small_face, big_face = _our_faces(bgr)[0], _our_faces(big)[0]
    np.testing.assert_allclose(big_face["right_eye"], np.array(small_face["right_eye"]) * 3, atol=6.0)
    np.testing.assert_allclose(big_face["left_eye"], np.array(small_face["left_eye"]) * 3, atol=6.0)
