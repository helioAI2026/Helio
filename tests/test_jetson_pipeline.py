import glob
import os

import cv2
import numpy as np
import pytest

from helio_jetson import eyes
from helio_jetson.pipeline import BadImage, Pipeline
from helio_jetson.runners import OrtRunner
from tests.jetson_fakes import FakeRunner, empty_yunet_outputs, eye_runner_with_logit, jpeg_bytes, put_face

YUNET = "model/face_detection_yunet_2023mar.onnx"
EYE = "model/eye_state.onnx"
SAMPLES = sorted(glob.glob("jetson/samples/*.jpg"))
needs_samples = pytest.mark.skipif(not SAMPLES, reason="sem fotos em jetson/samples (rode jetson/snap.py)")


def ort_pipeline():
    return Pipeline(OrtRunner(YUNET), OrtRunner(EYE), "ONNX Runtime (CPU)")


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


@needs_samples
@pytest.mark.parametrize("path", SAMPLES)
def test_matches_mac_pipeline(path):
    from src.eye_state import EyeStatePipeline

    mac = EyeStatePipeline(YUNET, EYE).process(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))
    res, _ = ort_pipeline().process(read_bytes(path))
    assert mac.p_closed is not None and res["p_closed"] is not None
    assert res["eyes"]["right"]["p"] == pytest.approx(mac.p_right, abs=1e-3)
    assert res["eyes"]["left"]["p"] == pytest.approx(mac.p_left, abs=1e-3)
    assert res["p_closed"] == pytest.approx(mac.p_closed, abs=1e-3)
    assert res["verdict"] == ("CLOSED" if res["p_closed"] > 0.5 else "OPEN")


@needs_samples
def test_closed_samples_mostly_closed():
    p = ort_pipeline()
    for label, verdict in (("open", "OPEN"), ("closed", "CLOSED")):
        files = [f for f in SAMPLES if os.path.basename(f).startswith(label + "_")]
        hits = sum(p.process(read_bytes(f))[0]["verdict"] == verdict for f in files)
        assert files and hits >= 2 * len(files) / 3.0, (label, hits, len(files))


@needs_samples
def test_exif_rotated_phone_photo_is_upright():
    from tests.jetson_fakes import exif_rotated_jpeg

    upright = cv2.imread(SAMPLES[0])
    res, _ = ort_pipeline().process(exif_rotated_jpeg(upright))
    assert res["image"] == {"w": upright.shape[1], "h": upright.shape[0]}
    assert res["face"] is not None and res["verdict"] != "NO_FACE"


def test_no_face_gives_no_face_verdict():
    res, annotated = ort_pipeline().process(jpeg_bytes())
    assert res["verdict"] == "NO_FACE"
    assert res["p_closed"] is None and res["face"] is None
    assert res["image"] == {"w": 640, "h": 480}
    assert annotated.shape == (480, 640, 3)


@pytest.mark.parametrize("data", [b"not an image", b""])
def test_bad_bytes_raise_bad_image(data):
    with pytest.raises(BadImage):
        ort_pipeline().process(data)


def test_one_eye_out_of_frame_uses_other():
    def face_outputs(_):
        out = empty_yunet_outputs()
        # stride 32, row 7, col 0: right eye at x≈3 px (box leaves the frame), left eye at x=64 px
        put_face(out, 32, 7, 0, 0.95, 4.0, (0.1, 0.0), (2.0, 0.0))
        return out

    eye_runner = eye_runner_with_logit(2.0)
    res, _ = Pipeline(FakeRunner(face_outputs), eye_runner, "fake").process(jpeg_bytes())
    assert res["eyes"]["right"] is None
    assert res["eyes"]["left"]["p"] == pytest.approx(1 / (1 + np.exp(-2.0)))
    assert res["p_closed"] == pytest.approx(res["eyes"]["left"]["p"])
    assert res["verdict"] == "CLOSED"
    assert eye_runner.calls == [(1, 1, 64, 64)]      # one batch with only the valid crop


def test_pipeline_picks_best_face():
    def face_outputs(_):
        out = empty_yunet_outputs()
        put_face(out, 32, 4, 4, 0.80, 3.0, (-0.5, 0.0), (0.5, 0.0))     # weaker face at (144, 144)
        put_face(out, 32, 7, 12, 0.97, 3.0, (-0.5, 0.0), (0.5, 0.0))    # best face at (400, 240)
        return out

    res, _ = Pipeline(FakeRunner(face_outputs), eye_runner_with_logit(-3.0), "fake").process(jpeg_bytes())
    assert res["face"]["score"] == pytest.approx(0.97, abs=1e-4)
    x, y, w, h = res["face"]["box"]
    assert x + w / 2 == pytest.approx(12 * 32) and y + h / 2 == pytest.approx(7 * 32)
    assert res["verdict"] == "OPEN"
    assert res["eyes"]["right"]["box"] is not None and res["eyes"]["left"]["box"] is not None


def test_timings_present():
    res, _ = ort_pipeline().process(jpeg_bytes())
    t = res["timings_ms"]
    assert set(t) == {"decode", "face", "eyes", "total"}
    assert min(t.values()) >= 0
    assert t["total"] >= t["face"] + t["eyes"]
    assert res["backend"] == "ONNX Runtime (CPU)"


def test_eye_boxes_ignore_tiny_faces():
    face = {"right_eye": [100.0, 100.0], "left_eye": [110.0, 100.0]}   # 10 px < 12 px
    assert eyes.eye_boxes(face, (480, 640)) == (None, None)


def test_crop_eye_is_64x64_float():
    gray = np.full((480, 640), 255, np.uint8)
    crop = eyes.crop_eye(gray, (10, 10, 50, 50))
    assert crop.shape == (64, 64) and crop.dtype == np.float32 and crop.max() == pytest.approx(1.0)
