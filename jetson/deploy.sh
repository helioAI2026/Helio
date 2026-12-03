#!/bin/bash
# No Mac: copia jetson/ e os modelos para a Jetson, checa a sintaxe no Python 3.6 de lá e gera as engines.
#   jetson/deploy.sh                    # padrão: matt@192.168.55.1 (cabo USB)
#   JETSON=user@host jetson/deploy.sh
#   RSYNC_OPTS=--bwlimit=500 jetson/deploy.sh   # link USB instável: limita a taxa (KB/s)
set -euo pipefail
cd "$(dirname "$0")/.."
JETSON=${JETSON:-matt@192.168.55.1}
DEST=helio-jetson
echo "== copiando para $JETSON:~/$DEST"
ssh "$JETSON" "mkdir -p $DEST/model $DEST/samples"
rsync -a ${RSYNC_OPTS:-} --exclude samples --exclude snap.py --exclude serial_upload.py --exclude __pycache__ --exclude model jetson/ "$JETSON:$DEST/"
rsync -aL ${RSYNC_OPTS:-} model/face_detection_yunet_2023mar.onnx model/eye_state.onnx "$JETSON:$DEST/model/"
if ls jetson/samples/*.jpg >/dev/null 2>&1; then
  rsync -a ${RSYNC_OPTS:-} jetson/samples/ "$JETSON:$DEST/samples/"
fi
echo "== checando a sintaxe no Python da Jetson"
ssh "$JETSON" "cd $DEST && python3 -m compileall -q -x model . > /dev/null && echo ok"
echo "== engines TensorRT"
ssh "$JETSON" "bash $DEST/build_engines.sh"
echo
echo "Para iniciar:  ssh $JETSON 'cd $DEST && python3 server.py'"
echo "Pagina:        http://${JETSON#*@}:8080"
