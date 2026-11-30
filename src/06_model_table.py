"""Fase 3/4 - Tabla de modelado: target (retiros) + calendario + rezagos + perfil.
Los atributos históricos (medias) se calculan SOLO con el tramo de entrenamiento
para evitar fuga de información. Escribe data/gold/modeling.parquet.
"""
import duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"; TMP = ROOT / "data" / "tmp"
DH = str(GOLD / "demand_hourly.parquet")
CLUST = str(GOLD / "station_clusters.csv")
TRAIN_END = "2026-08-01"   # entrenamiento: ts < TRAIN_END ; prueba: ts >= TRAIN_END

con = duckdb.connect(); con.execute("PRAGMA threads=4")
con.execute("PRAGMA memory_limit='6GB'"); con.execute(f"PRAGMA temp_directory='{TMP}'")

con.execute(f"""
CREATE OR REPLACE TABLE base AS
SELECT d.station, d.ts, d.retiros, d.hora, d.dow, d.mes,
       CAST(d.es_finde AS INT) es_finde, CAST(d.es_festivo AS INT) es_festivo,
       CAST(d.es_no_laboral AS INT) es_no_laboral,
       c.cluster
FROM read_parquet('{DH}') d
LEFT JOIN read_csv('{CLUST}', header=true) c ON d.station = CAST(c.station AS VARCHAR)
""")

# Rezagos por estación (rejilla horaria continua dentro de vigencia)
con.execute(f"""
CREATE OR REPLACE TABLE lagged AS
SELECT *,
    lag(retiros, 1)   OVER w AS lag1,
    lag(retiros, 24)  OVER w AS lag24,
    lag(retiros, 168) OVER w AS lag168
FROM base
WINDOW w AS (PARTITION BY station ORDER BY ts)
""")

# Medias históricas aprendidas en TRAIN (evitan leakage)
con.execute(f"""
CREATE OR REPLACE TABLE hist_sdh AS
SELECT station, hora, dow, avg(retiros) AS media_sdh
FROM base WHERE ts < TIMESTAMP '{TRAIN_END}'
GROUP BY station, hora, dow
""")
con.execute(f"""
CREATE OR REPLACE TABLE hist_s AS
SELECT station, avg(retiros) AS media_s
FROM base WHERE ts < TIMESTAMP '{TRAIN_END}'
GROUP BY station
""")

con.execute(f"""
COPY (
SELECT l.station, l.ts, l.retiros AS y,
       l.hora, l.dow, l.mes, l.es_finde, l.es_festivo, l.es_no_laboral,
       cos(2*pi()*l.hora/24) AS hora_cos, sin(2*pi()*l.hora/24) AS hora_sin,
       cos(2*pi()*l.dow/7)   AS dow_cos,  sin(2*pi()*l.dow/7)   AS dow_sin,
       l.lag1, l.lag24, l.lag168,
       coalesce(hs.media_sdh, 0) AS media_sdh,
       coalesce(h2.media_s, 0)   AS media_s,
       coalesce(l.cluster, -1)   AS cluster,
       (l.ts < TIMESTAMP '{TRAIN_END}') AS is_train
FROM lagged l
LEFT JOIN hist_sdh hs USING (station, hora, dow)
LEFT JOIN hist_s   h2 USING (station)
WHERE l.lag168 IS NOT NULL
) TO '{GOLD/'modeling.parquet'}' (FORMAT PARQUET)
""")
n, ntr, nte = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE is_train),
    count(*) FILTER (WHERE NOT is_train) FROM read_parquet('{GOLD/'modeling.parquet'}')""").fetchone()
print(f"[model_table] filas: {n:,} | train: {ntr:,} | test: {nte:,}")
print(f"[model_table] -> {GOLD/'modeling.parquet'}")
