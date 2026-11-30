#!/usr/bin/env bash
# Arma el zip distribuible del proyecto (para pasarlo al equipo).
#   bash hacer_zip.sh             -> incluye los CSV crudos (corre tal cual)
#   bash hacer_zip.sh --sin-datos -> solo código (los CSV se agregan aparte)
# Siempre excluye el entorno virtual y los datos generados (se regeneran con run_all.sh).
set -euo pipefail
cd "$(dirname "$0")"
NAME="proyecto_ecobici.zip"
INCLUDE_DATA=1
[ "${1:-}" = "--sin-datos" ] && INCLUDE_DATA=0
rm -f "$NAME"

PATHS=(src reports/informe.tex reports/informe.pdf reports/metrics.csv
       notebooks catalog/stations.csv figures requirements.txt run_all.sh
       hacer_zip.sh README.md)
[ -f propuesta.pdf ] && PATHS+=(propuesta.pdf)
[ -f propuesta.tex ] && PATHS+=(propuesta.tex)
if [ "$INCLUDE_DATA" = 1 ]; then PATHS+=(data/raw); fi   # zip sigue los symlinks y guarda el CSV real

zip -r -q "$NAME" "${PATHS[@]}" \
  -x '*/__pycache__/*' -x '*.pyc' -x '.DS_Store' -x '*/.DS_Store' -x '*.ipynb_checkpoints/*'
echo "creado $NAME"
du -h "$NAME"
