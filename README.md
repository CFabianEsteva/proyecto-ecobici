# Ecobici 2025–2026 · Perfiles de uso y predicción de demanda horaria

Proyecto de Minería de Datos (CRISP-DM) sobre los viajes de Ecobici CDMX,
enero 2025 – octubre 2026 (22 archivos mensuales, ≈35.6 millones de viajes).

Integrantes: Briones Sánchez Erick Alan, Esteva Gallegos Carlos Fabián,
López Espinoza Ashley Yael.

## Cómo ejecutarlo (en cualquier equipo)

Requisitos: **Python 3.9+**. Para generar el PDF del informe, además `tectonic`
(opcional; en Mac: `brew install tectonic`).

> En **macOS**, XGBoost necesita la librería OpenMP. Si al correr aparece un error
> al importar `xgboost`, instala: `brew install libomp`. En Linux no hace falta.

1. Coloca los **22 archivos** `20YY-MM.csv` (de 2025-01 a 2026-10) en `data/raw/`.
   - Si vienen en este zip, ya están ahí.
   - También puedes dejarlos en la raíz del proyecto o definir `RAW_DIR=/ruta`.
2. Corre todo de principio a fin:
   ```bash
   bash run_all.sh
   ```
   El script crea el entorno virtual, instala dependencias (`requirements.txt`)
   y ejecuta el pipeline completo. La primera vez tarda unos minutos.

Resultados: figuras en `figures/`, informe en `reports/informe.pdf`,
notebook en `notebooks/analisis.ipynb`, métricas en `reports/metrics.csv`.

> Nota: la etapa 01 descarga las coordenadas de estaciones desde el feed GBFS
> (requiere internet). Si no hay conexión, usa el `catalog/stations.csv` incluido.

## Flujo (CRISP-DM + arquitectura medallion)
```
data/raw (CSV crudos)
  → bronze : perfilado/inventario por archivo        src/01
  → silver : limpieza, validación, parquet           src/02
  → gold   : demanda estación-hora, perfiles, modelo src/03
  → EDA (figuras)                                     src/04
  → agrupamiento k-medias (4 perfiles)                src/05
  → tabla de modelado + modelos (baseline/lineal/árbol/XGBoost)  src/06, src/07
```

| Capa | Qué contiene | Ubicación |
|------|--------------|-----------|
| raw    | CSV mensuales originales | `data/raw/` |
| bronze | metadatos y perfilado por archivo | `data/bronze/bronze_log.json` |
| silver | viajes limpios, validados, deduplicados (parquet) | `data/silver/trips/` |
| gold   | demanda estación-hora, perfiles, tabla de modelado | `data/gold/` |

## Estructura
```
src/        pipeline numerado 01→07 (+ make_notebook)
catalog/    catálogo de estaciones (coordenadas GBFS)
figures/    figuras PNG (EDA, clusters, modelos)
reports/    informe.tex / informe.pdf, metrics.csv
notebooks/  analisis.ipynb
requirements.txt, run_all.sh
```

## Resultados
- **Descriptivo:** 4 perfiles de estación (k-medias) espacialmente coherentes.
- **Predictivo:** incorporar el perfil de estación mejora la predicción de
  retiros por estación-hora frente al modelo de referencia
  (MAE 1.53 → 1.44, R² 0.63 → 0.70 con XGBoost).

## Notas de calidad de datos
- Ventana 2025–2026: sistema de bicicletas negras ya expandido.
- Esquema no estable: `Edad` entero→decimal y fin de línea LF→CRLF desde 2026-06
  (silver procesa archivo por archivo para respetarlo).
- Validación: arribo ≥ retiro, duración 1 min–24 h, retiro dentro de ventana
  (se aceptó el 99.99 % de los registros).
- Coordenadas desde el feed GBFS (los viajes no traen coordenadas).
- La demanda es **observada**, no real: los picos de estaciones saturadas
  están censurados.
