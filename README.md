# Helio — Edge

Detector de sonolência que roda no dispositivo (hoje no MacBook; depois no Jetson Nano).

## Modos (`DETECTOR` em `config.py`)

| Modo        | O que roda                                                                          |
| ----------- | ----------------------------------------------------------------------------------- |
| `mediapipe` | Pipeline original: MediaPipe Face Landmarker → EAR → PERCLOS                        |
| `eyestate`  | YuNet (rosto + olhos) → classificador próprio aberto/fechado (`p_closed`) → PERCLOS |
| `compare`   | Os dois no mesmo quadro; o MediaPipe controla alarme/log, o modelo aparece no HUD   |

```bash
uv sync
uv run python scripts/download_models.py   # YuNet → model/
HELIO_OFFLINE=1 uv run main.py              # sem AWS/MQTT; "q" sai
HELIO_CAMERA=1 HELIO_OFFLINE=1 uv run main.py   # outra câmera (ex.: Mac em vez do iPhone)
uv run pytest
```

`HELIO_OFFLINE=1` pula a conexão MQTT (útil sem credenciais AWS). No macOS, o terminal precisa
de permissão de câmera (Ajustes do Sistema → Privacidade e Segurança → Câmera).

## Modelo de estado dos olhos (`training/`)

Projeto `uv` separado (PyTorch fica fora do runtime). Dataset: **MRL Eye Dataset** (imagens de
olhos em infravermelho, uso para pesquisa), dividido **por pessoa** em treino/validação/teste.

```bash
cd training
uv sync
uv run python -m eyestate.download_mrl     # ou baixe o zip manualmente para data/mrlEyes_2018_01.zip
uv run python -m eyestate.train --data data/mrl --out checkpoints
uv run python -m eyestate.export --checkpoint checkpoints/best.pt   # → ../model/eye_state.onnx
uv run python -m eyestate.evaluate --onnx ../model/eye_state.onnx --checkpoint checkpoints/best.pt
```

Avaliação na sua webcam (só avaliação, não treino):

```bash
uv run python -m eyestate.record_eval --out data/live    # "o" aberto, "c" fechado, espaço pausa, "q" sai
uv run python -m eyestate.evaluate --onnx ../model/eye_state.onnx --checkpoint checkpoints/best.pt --live data/live
```

Metas: ≥ 95% de acurácia nas pessoas de teste do MRL, ≥ 90% no clipe da webcam, modelo < 1 MB,
ONNX opset 13 (convertível para TensorRT no Jetson Nano).

## Benchmark na Jetson Nano (`scripts/bench_jetson.py`)

Script independente (só `numpy`, `opencv`, `onnxruntime`; compatível com Python 3.6) que roda o
`eye_state.onnx` nos recortes de `training/data/live` e mede acurácia e latência por quadro
(lote de 2 olhos). Usa CUDA se estiver disponível; `--cpu` força a CPU.

```bash
uv run python scripts/bench_jetson.py --cpu      # no Mac
```

Na Jetson (JetPack 4.6.x, Ubuntu 18.04, Python 3.6 — OpenCV já vem no JetPack):

```bash
# no Mac: copiar script, modelo e recortes
ssh <usuario>@<ip-da-jetson> mkdir -p helio
scp scripts/bench_jetson.py model/eye_state.onnx <usuario>@<ip-da-jetson>:helio/
scp -r training/data/live <usuario>@<ip-da-jetson>:helio/

# na Jetson
sudo apt install -y python3-pip
pip3 install -U pip        # o pip 9 do 18.04 não instala wheels aarch64 recentes
# onnxruntime-gpu: baixe a wheel para JetPack 4.6 / Python 3.6 em
# https://elinux.org/Jetson_Zoo#ONNX_Runtime e instale com pip3 install <arquivo>.whl
# (ela traz o numpy compatível; não instale numpy separado)
cd helio && python3 bench_jetson.py --model eye_state.onnx --data live
```

Se `import numpy` der `Illegal instruction (core dumped)` (problema conhecido do numpy 1.19.5
na Jetson), rode antes `export OPENBLAS_CORETYPE=ARMV8`.

| Máquina                | Backend | Recortes | Acurácia | Latência (média / p95) | Quadros/s |
| ---------------------- | ------- | -------- | -------- | ---------------------- | --------- |
| MacBook (M4)           | CPU     | 1.312    | 93,1%    | 0,44 ms / 0,71 ms      | ~2.250    |
| Jetson Nano            | _a preencher_ |    |          |                        |           |

A acurácia aqui (93,1%) é maior que os 92,2% do Status porque o clipe ganhou recortes de olho
aberto depois daquela medição (1.140 → 1.312); o avaliador do `training/` dá o mesmo 93,1%.

## Status (2026-11-12)

Pipeline construído e testado (`uv run pytest` no edge e em `training/`). Todas as metas foram atingidas:

- [x] treino real no MRL (15 épocas, ~3 min no M4/MPS; modelo ONNX de 311 KB, opset 13)
- [x] ≥ 95% nos sujeitos de teste do MRL — **96,0%** (ROC-AUC 0,996; 6 pessoas, 10.392 imagens).
  Erro mais comum: olho aberto classificado como fechado (364 de 3.872 abertos)
- [x] ≥ 90% no clipe da webcam (`record_eval`) — **92,2%** (1.140 recortes, 1 pessoa, câmera do Mac).
  Aqui o erro mais comum é o inverso: olho fechado lido como aberto (75 de 478), por causa da
  diferença entre webcam colorida e o infravermelho do MRL. Limiar mantido em 0,5
- [x] ≥ 30 FPS na webcam — **30 FPS** (limite da câmera; o pipeline sozinho roda a ~120 FPS) e o
  status chega a ALERTA com os olhos fechados por ~10 s

`model/eye_state.onnx` não vai para o git: gere-o com os comandos de treino acima.

Design: `docs/superpowers/specs/2026-11-12-eye-state-model-design.md`.
