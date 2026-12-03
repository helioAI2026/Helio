"""Roda o pipeline em samples/*.jpg e imprime p_closed, veredito e latência em JSON.

    python3 check_trt.py          # na Jetson (TensorRT)
    python check_trt.py --onnx    # no Mac (ONNX Runtime), para comparar
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from helio_jetson import runners  # noqa: E402
from helio_jetson.pipeline import Pipeline  # noqa: E402


def make_pipeline(onnx, model_dir):
    if onnx:
        return Pipeline(runners.OrtRunner(os.path.join(model_dir, "face_detection_yunet_2023mar.onnx")),
                        runners.OrtRunner(os.path.join(model_dir, "eye_state.onnx")), runners.OrtRunner.name)
    return Pipeline(runners.TrtRunner(os.path.join(model_dir, "yunet_fp16.engine")),
                    runners.TrtRunner(os.path.join(model_dir, "eye_state_fp16.engine")), runners.TrtRunner.name)


def main():
    onnx = "--onnx" in sys.argv
    model_dir = os.path.join(HERE, "model")
    if not os.path.isdir(model_dir):
        model_dir = os.path.join(HERE, "..", "model")
    pipeline = make_pipeline(onnx, model_dir)
    report = {}
    for path in sorted(glob.glob(os.path.join(HERE, "samples", "*.jpg"))):
        with open(path, "rb") as f:
            data = f.read()
        pipeline.process(data)  # aquecimento
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            res, _ = pipeline.process(data)
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        report[os.path.basename(path)] = {
            "p_closed": None if res["p_closed"] is None else round(res["p_closed"], 4),
            "verdict": res["verdict"],
            "median_ms": round(times[len(times) // 2], 1),
            "face_ms": round(res["timings_ms"]["face"], 1),
            "eyes_ms": round(res["timings_ms"]["eyes"], 1),
        }
    print(json.dumps({"backend": pipeline.backend, "results": report}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
