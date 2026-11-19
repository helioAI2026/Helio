# Benchmark do modelo de olhos na Jetson Nano — design curto

## Intenção

Mostrar que a Jetson Nano consegue rodar o `model/eye_state.onnx`. Não é um sistema
completo: é uma prova de que roda, com números.

## Metas

- Rodar o `eye_state.onnx` na Jetson com ONNX Runtime e imprimir:
  - acurácia nos 1.312 recortes de `training/data/live/{open,closed}` (esperado ≈ 92,2%,
    o mesmo número do Mac, mostrando que a inferência está correta);
  - latência por inferência (média e p95, em ms) e inferências por segundo;
  - qual backend rodou (CUDA ou CPU).
- O mesmo script roda no Mac, para comparar lado a lado.

## Fora do escopo

Stream de vídeo, YuNet, PERCLOS, alarme, HUD, TensorRT e o pipeline completo.

## Restrições

- Jetson Nano: JetPack 4.6.x, Ubuntu 18.04, **Python 3.6**. Por isso o script não importa
  `src/` e usa só `numpy`, `opencv` e `onnxruntime` (sem `uv`, sem MediaPipe e sem sintaxe
  além do 3.6).
- O pré-processamento tem que ser idêntico ao de `src/eye_state/classifier.py`.

## Abordagens consideradas

- **A. Stream ao vivo do PC para a Jetson:** descartada. Não é reproduzível e dá mais
  trabalho do que "mostrar que roda" pede.
- **B. Rodar a partir de dados gravados (escolhida):** reproduzível e comparável com o Mac.
- **C. Stream e arquivo:** descartada pelo mesmo motivo da A.

Dentro da B, ficou só o classificador sobre os recortes existentes. O pipeline completo
exigiria gravar um clipe novo com quadros inteiros.

## Decidido

- Script único: `scripts/bench_jetson.py`, com `--model`, `--data` e opção de rodas de
  aquecimento.
- Na Jetson: instalar o `onnxruntime-gpu` (wheel para Python 3.6 da NVIDIA) e copiar o
  script, o modelo e os recortes via `scp`.

## Escolhas deixadas ao implementador

- Formato exato da saída (texto simples no terminal).
- Número de rodas de aquecimento e de repetições na medição da latência.
