#!/bin/bash
# No Mac: acerta o relógio da Jetson pelo do Mac (ela não tem internet nem bateria de relógio)
# e inicia o servidor em primeiro plano. Pede a senha do sudo da Jetson. Ctrl-C encerra.
#   jetson/start.sh
#   JETSON=user@host jetson/start.sh
set -euo pipefail
JETSON=${JETSON:-matt@192.168.55.1}
exec ssh -t "$JETSON" "sudo date -s @$(date +%s) > /dev/null && cd helio-jetson && exec python3 server.py"
