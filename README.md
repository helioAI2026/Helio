# Helio — Detecção de Sonolência ao Volante

Sistema de detecção de sonolência em tempo real para motoristas, utilizando webcam e análise de landmarks faciais.

## Visão Geral

O Helio monitora o rosto do motorista pela webcam e calcula continuamente um score de sonolência baseado em duas métricas complementares:

- **EAR (Eye Aspect Ratio)** — mede a proporção de abertura dos olhos quadro a quadro (reação rápida)
- **PERCLOS (Percentage of Eye Closure)** — mede o percentual de tempo com os olhos fechados em uma janela deslizante de 30 segundos (indicador robusto de longo prazo)

O score final combina as duas métricas: `score = 0.3 × score_EAR + 0.7 × score_PERCLOS`

### Estados de Alerta

| Status | Score | Visual |
|--------|-------|--------|
| NORMAL | < 30% | HUD verde |
| AVISO  | 30–60% | HUD laranja |
| ALERTA | ≥ 60% | HUD vermelho + overlay de tela vermelha + alarme sonoro |

## Requisitos

- Python 3.14+
- Webcam
- [`uv`](https://docs.astral.sh/uv/) (gerenciador de pacotes recomendado)

## Instalação

```bash
git clone https://github.com/helioAI2026/Helio.git
cd Helio
uv sync
```

## Uso

```bash
uv run python main.py
```

Pressione `Q` para sair.

## Configuração

Todos os parâmetros estão em [config.py](config.py). Principais configurações:

| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `EAR_THRESHOLD` | 0.20 | Valor de EAR abaixo do qual os olhos são considerados fechados |
| `PERCLOS_WINDOW_SECONDS` | 30 | Duração da janela deslizante para cálculo do PERCLOS |
| `PERCLOS_THRESHOLD` | 0.20 | Proporção de PERCLOS que começa a contribuir para o score |
| `EAR_WEIGHT` / `PERCLOS_WEIGHT` | 0.3 / 0.7 | Pesos do score entre EAR e PERCLOS |
| `CAMERA_ID` | 0 | Índice da câmera (0 = webcam padrão) |

## Estrutura do Projeto

```
Helio/
├── main.py              # Ponto de entrada
├── config.py            # Todos os parâmetros configuráveis
├── model/
│   └── face_landmarker.task  # Modelo de landmarks faciais do MediaPipe
└── src/
    ├── app.py               # Loop principal e orquestração
    ├── face_detector.py     # Extração de landmarks via MediaPipe + cálculo do EAR
    ├── sleepiness_detector.py  # Cálculo do PERCLOS e score de sonolência
    ├── alert.py             # Renderização do HUD e overlay
    ├── video.py             # Captura de câmera e exibição
    └── event_logger.py      # Persistência do log de sessão
```

## Como Funciona

1. Cada frame é passado ao `FaceDetector`, que usa o Face Landmarker do MediaPipe para extrair 478 landmarks faciais.
2. Seis landmarks por olho são usados para calcular o EAR pela fórmula: `EAR = (||p2–p6|| + ||p3–p5||) / (2 × ||p1–p4||)`.
3. O `SleepinessDetector` mantém um buffer circular de valores de EAR na janela configurada e deriva o PERCLOS.
4. O score ponderado determina o estado de alerta, que o `Alert` renderiza como HUD com barra de progresso na tela.
5. Eventos de alerta são persistidos em um arquivo de log de sessão pelo `EventLogger`.

## Dependências

| Biblioteca | Finalidade |
|------------|------------|
| `opencv-python` | Captura de câmera e renderização de frames |
| `mediapipe` | Modelo de detecção de landmarks faciais |
| `numpy` | Cálculos com coordenadas dos landmarks |
| `scipy` | Utilitários de processamento de sinais |

## Edge: modos de detecção e modelo de estado dos olhos

Detector de sonolência que roda no dispositivo (hoje no MacBook; depois no Jetson Nano).

### Modos (`DETECTOR` em `config.py`)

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

### Modelo de estado dos olhos (`training/`)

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

### Demonstração ao vivo na Jetson Nano (`jetson/`)

Servidor que roda na Jetson: recebe uma foto, roda YuNet + `eye_state` na GPU (TensorRT FP16) e
devolve o veredito; a própria Jetson serve uma página que mostra o resultado, os tempos, os
sinais vitais da placa e o terminal do servidor ao vivo. Instalação e roteiro da apresentação em
[`jetson/README.md`](jetson/README.md).

```bash
jetson/deploy.sh                              # uma vez
jetson/start.sh                               # acerta o relógio e inicia o servidor na Jetson
open http://192.168.55.1:8080 && jetson/send.sh foto.jpg
```

### Benchmark na Jetson Nano (`scripts/bench_jetson.py`)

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

### Status (2026-11-12)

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
