"""Tira fotos de teste pela webcam do Mac (olhos abertos / fechados) para jetson/samples/.

    uv run python jetson/snap.py            # automático: avisa em voz alta e fotografa
    uv run python jetson/snap.py --manual   # janela de prévia: "o" aberto, "c" fechado, "q" sai

As fotos são do usuário e não vão para o git (jetson/samples/ está no .gitignore).
Roda só no Mac (fora da checagem de sintaxe do Python 3.6).
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

import cv2

OUT = Path(__file__).resolve().parent / "samples"


def say(text: str) -> None:
    print(text, flush=True)
    try:
        subprocess.run(["say", "-v", "Luciana", text], check=False, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def next_path(label: str) -> Path:
    n = len(list(OUT.glob(f"{label}_*.jpg"))) + 1
    return OUT / f"{label}_{n:02d}.jpg"


def grab(cap: cv2.VideoCapture, warm: int = 5):
    frame = None
    for _ in range(warm):  # descarta quadros velhos do buffer
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Não consegui ler a câmera (permissão de câmera para o terminal?)")
    return frame


def save(frame, label: str) -> None:
    path = next_path(label)
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"salvo {path.name} {frame.shape[1]}x{frame.shape[0]}", flush=True)


def auto(cap: cv2.VideoCapture, count: int) -> None:
    say("Vou tirar fotos para testar o Hélio. Olhe para a câmera.")
    time.sleep(2)
    for i in range(count):
        for label, cue in (("open", "Olhos abertos"), ("closed", "Feche os olhos")):
            say(f"{cue}. Três, dois, um.")
            time.sleep(0.4)
            save(grab(cap), label)
        say("Pode abrir.")
        time.sleep(0.8)
    say("Pronto, obrigado.")


def manual(cap: cv2.VideoCapture) -> None:
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Não consegui ler a câmera")
        cv2.imshow("snap: o=aberto c=fechado q=sai", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("o"):
            save(frame, "open")
        elif key == ord("c"):
            t0 = time.time()
            while time.time() - t0 < 1.5:
                ok, frame = cap.read()
                left = 1.5 - (time.time() - t0)
                view = frame.copy()
                cv2.putText(view, f"feche os olhos {left:.1f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.imshow("snap: o=aberto c=fechado q=sai", view)
                cv2.waitKey(1)
            save(grab(cap, 1), "closed")
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manual", action="store_true")
    ap.add_argument("--count", type=int, default=4, help="pares aberto/fechado no modo automático")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(int(os.environ.get("HELIO_CAMERA", "0")))
    if not cap.isOpened():
        raise SystemExit("Câmera indisponível (permissão de câmera para o terminal?)")
    try:
        manual(cap) if a.manual else auto(cap, a.count)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
