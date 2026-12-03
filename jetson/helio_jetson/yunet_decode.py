"""YuNet (face_detection_yunet_2023mar.onnx) sem cv2.FaceDetectorYN, que não existe no OpenCV 4.1.1
da Jetson. Mesmo pós-processamento do OpenCV: score = sqrt(cls * obj), caixa e 5 pontos por
âncora em cada passo (8, 16, 32), NMS e volta para os pixels da imagem original."""
import cv2
import numpy as np

INPUT_SIZE = 640
STRIDES = (8, 16, 32)


def prepare(bgr):
    """Imagem BGR uint8 -> (blob 1x3x640x640 float32 em BGR 0-255, escala aplicada)."""
    h, w = bgr.shape[:2]
    scale = float(INPUT_SIZE) / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.float32)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), scale


def _stride_candidates(outputs, s):
    cls = np.clip(outputs["cls_%d" % s].reshape(-1), 0, 1)
    obj = np.clip(outputs["obj_%d" % s].reshape(-1), 0, 1)
    score = np.sqrt(cls * obj)
    bbox = outputs["bbox_%d" % s].reshape(-1, 4)
    kps = outputs["kps_%d" % s].reshape(-1, 10)
    cols = INPUT_SIZE // s
    idx = np.arange(score.shape[0])
    c = (idx % cols).astype(np.float32)
    r = (idx // cols).astype(np.float32)
    cx, cy = (c + bbox[:, 0]) * s, (r + bbox[:, 1]) * s
    w, h = np.exp(bbox[:, 2]) * s, np.exp(bbox[:, 3]) * s
    boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
    eyes = np.stack([(kps[:, 0] + c) * s, (kps[:, 1] + r) * s,
                     (kps[:, 2] + c) * s, (kps[:, 3] + r) * s], axis=1)
    return score, boxes, eyes


def decode(outputs, scale, score_thr=0.7, nms_thr=0.3):
    """Saídas do YuNet -> lista de rostos (maior score primeiro), em pixels da imagem original:
    {"box": [x, y, w, h], "right_eye": [x, y], "left_eye": [x, y], "score": float}."""
    scores, boxes, eyes = [], [], []
    for s in STRIDES:
        sc, bx, ey = _stride_candidates(outputs, s)
        keep = sc >= score_thr
        scores.append(sc[keep])
        boxes.append(bx[keep])
        eyes.append(ey[keep])
    scores = np.concatenate(scores)
    if scores.size == 0:
        return []
    boxes = np.concatenate(boxes)
    eyes = np.concatenate(eyes)
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), score_thr, nms_thr)
    keep = np.array(keep).reshape(-1)
    faces = []
    for i in keep[np.argsort(-scores[keep])]:
        b, e = boxes[i] / scale, eyes[i] / scale
        faces.append({"box": [float(v) for v in b],
                      "right_eye": [float(e[0]), float(e[1])],
                      "left_eye": [float(e[2]), float(e[3])],
                      "score": float(scores[i])})
    return faces
