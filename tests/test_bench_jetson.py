import os

import cv2
import numpy as np
import pytest

from scripts import bench_jetson as b

MODEL = "model/eye_state.onnx"
needs_model = pytest.mark.skipif(not os.path.exists(MODEL), reason="model/eye_state.onnx ausente")


def _write_pngs(root, label, n, seed=0):
    d = root / label
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        cv2.imwrite(str(d / f"{i:05d}.png"), rng.integers(0, 256, (80, 80), dtype=np.uint8))


@pytest.fixture
def data(tmp_path):
    _write_pngs(tmp_path, "open", 2, seed=1)
    _write_pngs(tmp_path, "closed", 1, seed=2)
    return tmp_path


def test_load_samples_labels_and_shape(data):
    x, y = b.load_samples(str(data))
    assert x.shape == (3, 1, 64, 64) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert y.tolist() == [0, 0, 1]


def test_load_samples_empty_dir_exits(tmp_path):
    with pytest.raises(SystemExit):
        b.load_samples(str(tmp_path))


def test_load_samples_unreadable_png_names_path(tmp_path):
    (tmp_path / "open").mkdir()
    bad = tmp_path / "open" / "00000.png"
    bad.write_bytes(b"not a png")
    with pytest.raises(FileNotFoundError, match="00000.png"):
        b.load_samples(str(tmp_path))


def test_make_session_missing_model_exits(tmp_path):
    with pytest.raises(SystemExit):
        b.make_session(str(tmp_path / "nope.onnx"))


def test_accuracy_threshold():
    assert b.accuracy(np.array([0.9, 0.1, 0.6, 0.4]), np.array([1, 0, 0, 0])) == 0.75


@needs_model
def test_make_session_force_cpu_uses_cpu():
    s = b.make_session(MODEL, force_cpu=True)
    assert s.get_providers()[0] == "CPUExecutionProvider"


@needs_model
def test_predict_matches_classifier(data):
    from src.eye_state.classifier import EyeStateClassifier

    x, _ = b.load_samples(str(data))
    p = b.predict(b.make_session(MODEL, force_cpu=True), x, batch=2)
    expected = EyeStateClassifier(MODEL).predict(x[:, 0])
    assert p.shape == (3,)
    assert np.allclose(p, expected, atol=1e-5)


@needs_model
def test_measure_latency_keys():
    s = b.make_session(MODEL, force_cpu=True)
    r = b.measure_latency(s, np.zeros((4, 1, 64, 64), np.float32), warmup=2, runs=10)
    assert set(r) == {"mean_ms", "p95_ms", "per_s"}
    assert r["mean_ms"] > 0 and r["p95_ms"] >= r["mean_ms"] * 0.5
    assert r["per_s"] == pytest.approx(1000.0 / r["mean_ms"])


@needs_model
def test_main_prints_report(data, capsys):
    r = b.main(["--model", MODEL, "--data", str(data), "--cpu", "--runs", "10"])
    assert r["backend"] == "CPUExecutionProvider" and r["n"] == 3
    assert set(r) == {"backend", "n", "accuracy", "mean_ms", "p95_ms", "per_s"}
    out = capsys.readouterr().out
    for word in ("Backend", "Acuracia", "Latencia", "quadros/s"):
        assert word in out


@needs_model
def test_cli_survives_ascii_stdout(data):
    # Python 3.6 no Ubuntu 18.04 via ssh costuma ter stdout ASCII (locale C)
    import subprocess
    import sys
    env = dict(os.environ, PYTHONIOENCODING="ascii")
    for args in (["--model", MODEL, "--data", str(data), "--cpu", "--runs", "5"], ["--help"]):
        r = subprocess.run([sys.executable, "scripts/bench_jetson.py"] + args, env=env, capture_output=True)
        assert r.returncode == 0, r.stderr.decode()
