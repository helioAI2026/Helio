"""Bytes de uma foto -> rosto (YuNet) -> recortes dos olhos -> eye_state -> veredito."""
import time

import cv2
import numpy as np

from helio_jetson import eyes, yunet_decode

P_CLOSED_THRESHOLD = 0.5
GREEN, RED, WHITE, GRAY = (80, 200, 60), (60, 60, 230), (255, 255, 255), (170, 170, 170)


class BadImage(Exception):
    pass


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


class Pipeline(object):
    def __init__(self, face_runner, eye_runner, backend):
        self.face_runner = face_runner
        self.eye_runner = eye_runner
        self.backend = backend

    def process(self, data):
        """-> (resultado em dict, imagem BGR anotada)."""
        t_start = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if bgr is None:
            raise BadImage("imagem invalida")
        t_decode = _ms(t_start)

        t0 = time.perf_counter()
        blob, scale = yunet_decode.prepare(bgr)
        faces = yunet_decode.decode(self.face_runner.run({self.face_runner.input_name: blob}), scale)
        t_face = _ms(t0)

        h, w = bgr.shape[:2]
        result = {"image": {"w": w, "h": h}, "face": None, "eyes": {"right": None, "left": None},
                  "p_closed": None, "verdict": "NO_FACE", "backend": self.backend}
        t_eyes = 0.0
        if faces:
            face = faces[0]
            result["face"] = {"box": face["box"], "score": face["score"]}
            t0 = time.perf_counter()
            boxes = eyes.eye_boxes(face, bgr.shape)
            valid = [i for i, b in enumerate(boxes) if b is not None]
            if valid:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                crops = np.stack([eyes.crop_eye(gray, boxes[i]) for i in valid])[:, None]
                feed = {self.eye_runner.input_name: np.ascontiguousarray(crops, np.float32)}
                logit = self.eye_runner.run(feed)["logit"][:, 0]
                probs = 1.0 / (1.0 + np.exp(-logit.astype(np.float64)))
                for i, p in zip(valid, probs):
                    result["eyes"][("right", "left")[i]] = {"box": list(boxes[i]), "p": float(p)}
                result["p_closed"] = float(np.mean(probs))
                result["verdict"] = "CLOSED" if result["p_closed"] > P_CLOSED_THRESHOLD else "OPEN"
            t_eyes = _ms(t0)

        result["timings_ms"] = {"decode": t_decode, "face": t_face, "eyes": t_eyes, "total": _ms(t_start)}
        return result, annotate(bgr, result)


def annotate(bgr, result):
    img = bgr.copy()
    th = max(2, int(round(max(img.shape[:2]) / 400.0)))
    if result["face"] is not None:
        x, y, w, h = [int(round(v)) for v in result["face"]["box"]]
        cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, th)
    for side in ("right", "left"):
        eye = result["eyes"][side]
        if eye is not None:
            x0, y0, x1, y1 = eye["box"]
            color = RED if eye["p"] > P_CLOSED_THRESHOLD else GREEN
            cv2.rectangle(img, (x0, y0), (x1, y1), color, th)
    label = {"OPEN": ("OLHOS ABERTOS", GREEN), "CLOSED": ("OLHOS FECHADOS", RED),
             "NO_FACE": ("NENHUM ROSTO", GRAY)}[result["verdict"]]
    fs = max(0.8, img.shape[1] / 900.0)
    cv2.putText(img, label[0], (int(20 * fs), int(45 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3)
    cv2.putText(img, label[0], (int(20 * fs), int(45 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, label[1], th)
    return img
