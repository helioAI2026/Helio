#!/bin/bash
# Na Jetson: gera as engines TensorRT FP16 a partir dos ONNX (uma vez; alguns minutos). Pula as que existem.
set -euo pipefail
cd "$(dirname "$0")"
TRTEXEC=/usr/src/tensorrt/bin/trtexec
if [ ! -f model/yunet_fp16.engine ]; then
  echo "== YuNet -> model/yunet_fp16.engine"
  $TRTEXEC --onnx=model/face_detection_yunet_2023mar.onnx --saveEngine=model/yunet_fp16.engine --fp16 \
    > model/yunet_build.log 2>&1 || { tail -20 model/yunet_build.log; exit 1; }
fi
if [ ! -f model/eye_state_fp16.engine ]; then
  echo "== eye_state -> model/eye_state_fp16.engine"
  $TRTEXEC --onnx=model/eye_state.onnx --saveEngine=model/eye_state_fp16.engine --fp16 \
    --minShapes=input:1x1x64x64 --optShapes=input:2x1x64x64 --maxShapes=input:2x1x64x64 \
    > model/eye_build.log 2>&1 || { tail -20 model/eye_build.log; exit 1; }
fi
ls -l model/*.engine
