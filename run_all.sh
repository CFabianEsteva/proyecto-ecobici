#!/usr/bin/env bash
# Reproduce todo el proyecto de cero. Funciona en cualquier equipo (macOS/Linux).
#
# Requisitos previos: Python 3.9+ y los 22 CSV '20YY-MM.csv' en data/raw/
#   (o en la raíz del proyecto, o define RAW_DIR=/ruta/a/los/csv).
# El PDF del informe requiere 'tectonic' (opcional): brew install tectonic
#
# Uso:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

# 1) Entorno virtual + dependencias (se crea solo la primera vez)
if [ ! -d ".venv" ]; then
  echo "== creando entorno virtual =="
  python3 -m venv .venv
fi
PY=./.venv/bin/python
echo "== instalando dependencias =="
$PY -m pip install -q --upgrade pip
$PY -m pip install -q -r requirements.txt

# 2) Verificar que existan los CSV de entrada
if ! ls data/raw/20??-??.csv >/dev/null 2>&1 && ! ls 20??-??.csv >/dev/null 2>&1; then
  echo "ERROR: no encuentro los CSV '20YY-MM.csv'. Colócalos en data/raw/ (o la raíz)."
  exit 1
fi

# 3) Pipeline (cada etapa usa el producto de la anterior)
echo "== 01 catálogo (GBFS) + bronze ==";  $PY src/01_catalog_bronze.py
echo "== 02 silver (limpieza) ==";         $PY src/02_silver.py
echo "== 03 gold (demanda, perfiles) =="; $PY src/03_gold.py
echo "== 04 EDA (figuras) ==";             $PY src/04_eda.py
echo "== 05 agrupamiento (k-medias) ==";  $PY src/05_cluster.py
echo "== 06 tabla de modelado ==";         $PY src/06_model_table.py
echo "== 07 entrenamiento/evaluación =="; $PY src/07_train.py
echo "== notebook ==";                     $PY src/make_notebook.py

# 4) Informe PDF (solo si tectonic está instalado)
if command -v tectonic >/dev/null 2>&1; then
  echo "== informe PDF =="; (cd reports && tectonic informe.tex)
else
  echo "== informe PDF omitido (instala 'tectonic' para generarlo) =="
fi

echo "LISTO. Figuras en figures/, informe en reports/informe.pdf"
