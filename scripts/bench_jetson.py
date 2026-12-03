"""Benchmark do modelo de olhos (eye_state.onnx) — roda no Mac e na Jetson Nano.

Independente do resto do projeto: só numpy, opencv e onnxruntime, compatível com Python 3.6
(o Python do JetPack 4.6). Mede a acurácia nos recortes rotulados de record_eval
(<data>/{open,closed}/*.png) e a latência por quadro (lote de 2 olhos).

    python3 bench_jetson.py --model eye_state.onnx --data live
"""

import argparse
import glob
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 64
LABELS = (("open", 0), ("closed", 1))


def _load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def load_samples(data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    paths, labels = [], []
    for name, label in LABELS:
        found = sorted(glob.glob(os.path.join(data_dir, name, "*.png")))
        paths.extend(found)
        labels.extend([label] * len(found))
    if not paths:
        raise SystemExit("Nenhum PNG em {}/open ou {}/closed".format(data_dir, data_dir))
    x = np.stack([_load_gray(p) for p in paths])[:, None]
    return x, np.array(labels, dtype=np.int64)


def make_session(model_path: str, force_cpu: bool = False) -> ort.InferenceSession:
    if not os.path.isfile(model_path):
        raise SystemExit("Modelo não encontrado: {}".format(model_path))
    providers = ["CPUExecutionProvider"]
    if not force_cpu and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(model_path, providers=providers)


def predict(session: ort.InferenceSession, x: np.ndarray, batch: int = 256) -> np.ndarray:
    name = session.get_inputs()[0].name
    out = []
    for i in range(0, len(x), batch):
        logit = session.run(None, {name: np.ascontiguousarray(x[i:i + batch], dtype=np.float32)})[0][:, 0]
        out.append(1.0 / (1.0 + np.exp(-logit)))
    return np.concatenate(out)


def accuracy(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float:
    return float(((p > threshold).astype(np.int64) == y).mean())


def measure_latency(session: ort.InferenceSession, x: np.ndarray, batch: int = 2,
                    warmup: int = 20, runs: int = 500) -> Dict[str, float]:
    name = session.get_inputs()[0].name
    n = len(x)
    times = []
    for r in range(warmup + runs):
        idx = [(r * batch + k) % n for k in range(batch)]
        feed = {name: np.ascontiguousarray(x[idx], dtype=np.float32)}
        t0 = time.perf_counter()
        session.run(None, feed)
        dt = (time.perf_counter() - t0) * 1000.0
        if r >= warmup:
            times.append(dt)
    mean_ms = float(np.mean(times))
    return {"mean_ms": mean_ms, "p95_ms": float(np.percentile(times, 95)), "per_s": 1000.0 / mean_ms}


def main(argv: Optional[List[str]] = None) -> Dict[str, object]:
    ap = argparse.ArgumentParser(description="Benchmark do eye_state.onnx (Mac / Jetson Nano)")
    ap.add_argument("--model", default="model/eye_state.onnx")
    ap.add_argument("--data", default="training/data/live")
    ap.add_argument("--cpu", action="store_true", help="forca CPU mesmo com CUDA disponivel")
    ap.add_argument("--runs", type=int, default=500)
    a = ap.parse_args(argv)

    session = make_session(a.model, force_cpu=a.cpu)
    x, y = load_samples(a.data)
    acc = accuracy(predict(session, x), y)
    lat = measure_latency(session, x, runs=a.runs)
    report = {"backend": session.get_providers()[0], "n": len(y), "accuracy": acc}  # type: Dict[str, object]
    report.update(lat)

    print("Backend:   {}".format(report["backend"]))
    print("Recortes:  {}".format(len(y)))
    # saída só em ASCII: o Python 3.6 da Jetson via ssh costuma ter stdout ASCII (locale C)
    print("Acuracia:  {:.1f}%".format(acc * 100))
    print("Latencia:  {:.2f} ms/quadro (p95 {:.2f} ms) -> {:.0f} quadros/s   [lote de 2 olhos]".format(
        lat["mean_ms"], lat["p95_ms"], lat["per_s"]))
    sys.stdout.flush()
    return report


if __name__ == "__main__":
    main()
