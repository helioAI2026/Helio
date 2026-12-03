#!/bin/bash
# No Mac: envia uma foto para a Jetson e mostra a resposta.
#   jetson/send.sh foto.jpg
#   JETSON_URL=http://localhost:8080 jetson/send.sh foto.jpg   # servidor local (--onnx)
set -euo pipefail
[ $# -eq 1 ] && [ -f "$1" ] || { echo "uso: $0 foto.jpg|foto.png" >&2; exit 2; }
URL=${JETSON_URL:-http://192.168.55.1:8080}
case "$(echo "$1" | tr '[:upper:]' '[:lower:]')" in
  *.png) TYPE=image/png ;;
  *) TYPE=image/jpeg ;;
esac
NAME=$(printf '%s' "$(basename "$1")" | LC_ALL=C tr -c '[:print:]' '_')
curl -sS --fail-with-body --max-time 30 --data-binary @"$1" \
  -H "Content-Type: $TYPE" -H "X-Filename: $NAME" "$URL/infer" | python3 -m json.tool
