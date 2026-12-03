# Helio na Jetson Nano — inferência ao vivo

Prova de conceito para apresentação: você envia **uma foto** para a Jetson, ela acha o rosto
(YuNet) e classifica cada olho como aberto/fechado (`eye_state.onnx`), **os dois modelos na GPU
com TensorRT FP16**, e devolve o resultado em JSON. A própria Jetson serve uma página que mostra
tudo ao vivo: a foto anotada, o veredito, os tempos de cada etapa, os sinais vitais da placa
(GPU, CPU, memória, temperatura, energia) e o terminal do servidor, estilizado.

Nada é simulado: cada número da página vem da Jetson processando a foto que acabou de chegar.
Funciona sem internet, só com o cabo USB entre o Mac e a Jetson.

## Uma vez: instalar na Jetson

Pré-requisitos: JetPack 4.6.x na Jetson, cabo micro-USB ligado ao Mac (a Jetson aparece em
`192.168.55.1`) e os modelos em `edge/model/` (veja o README do `edge`).

```bash
cd edge
jetson/deploy.sh          # copia jetson/ e os modelos, checa o Python 3.6 e gera as engines (alguns minutos)
```

`JETSON=usuario@ip jetson/deploy.sh` usa outro endereço (ex.: pela rede).

Se a rede USB cair no meio da cópia (acontece com fonte fraca: o `rsync` trava ou dá
"Broken pipe"), copie os arquivos grandes pelo console serial, que continua de pé:
faça login em `screen /dev/cu.usbmodem* 115200`, saia do `screen` (Ctrl-A K) e rode
`python3 jetson/serial_upload.py /dev/cu.usbmodem… model/eye_state.onnx /home/matt/helio-jetson/model/eye_state.onnx`
(o mesmo para `face_detection_yunet_2023mar.onnx`); depois `ssh matt@192.168.55.1 'bash helio-jetson/build_engines.sh'`.

## Na apresentação

```bash
jetson/start.sh     # acerta o relógio da Jetson pelo do Mac e inicia o servidor (pede a senha do sudo)
```

O terminal mostra o log cru; Ctrl-C encerra. (À mão: `ssh matt@192.168.55.1`, depois
`cd ~/helio-jetson && python3 server.py`; sem acertar o relógio, os horários do log ficam errados.)

No Mac, abra **http://192.168.55.1:8080** (tela cheia: ⌃⌘F) e envie fotos:

- arrastando a foto para a página, ou pelo botão **Enviar foto**;
- pelo terminal: `jetson/send.sh foto.jpg` (a página atualiza do mesmo jeito).

Checklist:

- [ ] Jetson na **fonte de 5 V / 4 A (conector barrel, jumper J48)**. Com fonte fraca a placa
      registra alarmes de sobrecorrente e o link USB cai.
- [ ] Cabo micro-USB **de dados** entre a Jetson e o Mac; `ping 192.168.55.1` responde.
- [ ] Servidor iniciado e página aberta antes de começar (as engines levam ~10 s para carregar).
- [ ] Fotos com o rosto visível e razoavelmente de frente.

## Testar no Mac, sem a Jetson

```bash
uv run python jetson/server.py --onnx          # ONNX Runtime na CPU, http://localhost:8080
JETSON_URL=http://localhost:8080 jetson/send.sh jetson/samples/open_01.jpg
uv run pytest tests/test_jetson_*.py
```

Fotos de teste: `uv run python jetson/snap.py` (avisa em voz alta quando abrir/fechar os olhos) —
ficam em `jetson/samples/`, fora do git.

## API

`POST /infer` — corpo com a imagem (JPEG/PNG, até 10 MB) ou `multipart/form-data` com o campo
`file`. Resposta:

```json
{"id": 4, "verdict": "CLOSED", "p_closed": 0.998,
 "face": {"box": [750, 265, 355, 517], "score": 0.94},
 "eyes": {"right": {"box": [...], "p": 0.997}, "left": {"box": [...], "p": 0.999}},
 "timings_ms": {"decode": 3.6, "face": 7.1, "eyes": 1.2, "total": 12.0},
 "backend": "TensorRT FP16 (GPU)", "annotated_url": "/annotated/4.jpg", ...}
```

`verdict` é `OPEN`, `CLOSED` ou `NO_FACE`; fechado quando `p_closed > 0,5`. Outras rotas:
`GET /events` (eventos ao vivo, SSE), `GET /annotated/<id>.jpg`, `GET /health`.

## Como funciona

| Arquivo | Papel |
|---|---|
| `helio_jetson/yunet_decode.py` | Entrada 640×640 e decodificação do YuNet em numpy (o OpenCV 4.1.1 da Jetson não tem `FaceDetectorYN`) |
| `helio_jetson/eyes.py` | Recortes dos olhos (mesmas regras do pipeline do Mac) |
| `helio_jetson/pipeline.py` | Foto → rosto → olhos → veredito, com tempos e imagem anotada |
| `helio_jetson/runners.py` | `TrtRunner` (TensorRT + CUDA via `ctypes`) e `OrtRunner` (Mac) |
| `helio_jetson/vitals.py` | Lê o `tegrastats` |
| `server.py` | Servidor HTTP (só biblioteca padrão do Python 3.6) |
| `static/index.html` | A página (um arquivo, sem recursos externos) |

Diferença conhecida em relação ao Mac: a engine TensorRT tem entrada fixa de 640×640, então o
YuNet vê a foto reduzida, enquanto o `FaceDetectorYN` do Mac a vê inteira. Os pontos dos olhos
podem variar alguns pixels; nas fotos de teste o `p_closed` é o mesmo até a 3ª casa.

Design: `docs/superpowers/specs/2026-12-03-jetson-inference-poc-design.md`.
