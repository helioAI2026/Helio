"""Recortes dos olhos — mesmas regras de src/eye_state/geometry.py, em Python 3.6."""
import cv2
import numpy as np

EYE_CROP_SCALE = 0.6       # lado do recorte = 0.6 x distância entre os olhos
MIN_EYE_DISTANCE_PX = 12   # rosto menor que isso é ignorado
CROP_SIZE = 64


def eye_boxes(face, shape, scale=EYE_CROP_SCALE, min_dist=MIN_EYE_DISTANCE_PX):
    """(caixa_direita, caixa_esquerda), cada uma (x0, y0, x1, y1) ou None se sair do quadro."""
    h, w = shape[:2]
    right = np.array(face["right_eye"], np.float64)
    left = np.array(face["left_eye"], np.float64)
    dist = float(np.linalg.norm(left - right))
    if dist < min_dist:
        return None, None
    half = scale * dist / 2.0

    def box(center):
        x0, y0 = int(round(center[0] - half)), int(round(center[1] - half))
        x1, y1 = int(round(center[0] + half)), int(round(center[1] + half))
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        return x0, y0, x1, y1

    return box(right), box(left)


def crop_eye(gray, box, size=CROP_SIZE):
    x0, y0, x1, y1 = box
    crop = cv2.resize(gray[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    return crop.astype(np.float32) / 255.0
