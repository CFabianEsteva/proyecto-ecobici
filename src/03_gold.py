"""
Fase 3 (Preparación) - capa GOLD.
Genera:
  (i)  demand_hourly.parquet  -> retiros y arribos por estación y hora, con
       rejilla completa (ceros) dentro de la vigencia de cada estación y
       atributos de calendario (incluye festivos MX).
  (ii) station_profile.parquet -> vector normalizado de uso por hora del día y
       tipo de día (día hábil / fin de semana), para el agrupamiento.
También une coordenadas del catálogo GBFS.
"""
import duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SILVER = ROOT / "data" / "silver"
GOLD = ROOT / "data" / "gold"
CATALOG = ROOT / "catalog"
TMP = ROOT / "data" / "tmp"
GOLD.mkdir(parents=True, exist_ok=True)

TRIPS = str(SILVER / "trips" / "**" / "*.parquet")
STATIONS = str(CATALOG / "stations.csv")

# Festivos MX relevantes para movilidad (obligatorios + Semana Santa + temporada).
HOLIDAYS = [
    # 2025
    "2025-01-01", "2025-02-03", "2025-03-17", "2025-04-17", "2025-04-18",
    "2025-05-01", "2025-09-16", "2025-11-17", "2025-12-25",
    # 2026
    "2026-01-01", "2026-02-02", "2026-03-16", "2026-04-02", "2026-04-03",
    "2026-05-01", "2026-09-16", "2026-11-16", "2026-12-25",
]

con = duckdb.connect()
con.execute("PRAGMA memory_limit='6GB'")
con.execute(f"PRAGMA temp_directory='{TMP}'")
con.execute("PRAGMA threads=4")

con.execute("CREATE OR REPLACE TABLE holidays(d DATE)")
con.executemany("INSERT INTO holidays VALUES (?)", [(h,) for h in HOLIDAYS])

# Eventos por estación y hora (retiros y arribos en un solo stream)
con.execute(f"""
CREATE OR REPLACE TABLE events AS
SELECT est_retiro AS station, date_trunc('hour', retiro_ts) AS ts, 'retiro' AS tipo
FROM read_parquet('{TRIPS}')
UNION ALL
SELECT est_arribo AS station, date_trunc('hour', arribo_ts) AS ts, 'arribo' AS tipo
FROM read_parquet('{TRIPS}')
""")

# Vigencia por estación (primer y último hora con actividad)
con.execute("""
CREATE OR REPLACE TABLE vigencia AS
SELECT station, min(ts) AS h0, max(ts) AS h1, count(*) AS eventos
FROM events GROUP BY station
""")
nst = con.execute("SELECT count(*) FROM vigencia").fetchone()[0]
print(f"[gold] estaciones con actividad: {nst}")

# Conteos por estación-hora
con.execute("""
CREATE OR REPLACE TABLE counts AS
SELECT station, ts,
       count(*) FILTER (WHERE tipo='retiro') AS retiros,
       count(*) FILTER (WHERE tipo='arribo') AS arribos
FROM events GROUP BY station, ts
""")

# Rejilla completa por estación dentro de su vigencia + join de conteos + calendario
con.execute(f"""
COPY (
WITH grid AS (
    SELECT v.station, g.ts
    FROM vigencia v,
         LATERAL (SELECT unnest(generate_series(v.h0, v.h1, INTERVAL 1 HOUR)) AS ts) g
),
j AS (
    SELECT grid.station, grid.ts,
           coalesce(c.retiros,0) AS retiros,
           coalesce(c.arribos,0) AS arribos
    FROM grid LEFT JOIN counts c USING (station, ts)
)
SELECT
    j.station, j.ts, j.retiros, j.arribos,
    (j.arribos - j.retiros) AS flujo_neto,
    hour(j.ts)                       AS hora,
    dayofweek(j.ts)                  AS dow,          -- 0=domingo..6=sabado
    (dayofweek(j.ts) IN (0,6))       AS es_finde,
    month(j.ts)                      AS mes,
    (h.d IS NOT NULL)                AS es_festivo,
    ((dayofweek(j.ts) IN (0,6)) OR (h.d IS NOT NULL)) AS es_no_laboral,
    s.lat, s.lon, s.capacity, s.name AS station_name
FROM j
LEFT JOIN holidays h ON CAST(j.ts AS DATE) = h.d
LEFT JOIN read_csv('{STATIONS}', header=true, all_varchar=false) s
       ON j.station = CAST(s.station_key AS VARCHAR)
) TO '{GOLD/'demand_hourly.parquet'}' (FORMAT PARQUET)
""")
nrows = con.execute(f"SELECT count(*) FROM read_parquet('{GOLD/'demand_hourly.parquet'}')").fetchone()[0]
with_coord = con.execute(f"SELECT count(DISTINCT station) FROM read_parquet('{GOLD/'demand_hourly.parquet'}') WHERE lat IS NOT NULL").fetchone()[0]
print(f"[gold] demand_hourly: {nrows:,} filas (estación-hora); estaciones con coordenadas: {with_coord}")

# Perfil por estación: uso medio por hora del día x tipo de día, normalizado
con.execute(f"""
COPY (
WITH base AS (
    SELECT station, hora, es_finde,
           avg(retiros) AS r, avg(arribos) AS a
    FROM read_parquet('{GOLD/'demand_hourly.parquet'}')
    GROUP BY station, hora, es_finde
),
piv AS (
    SELECT station,
           hora,
           CASE WHEN es_finde THEN 'fde' ELSE 'lab' END AS dtipo,
           (r + a) AS uso
    FROM base
),
tot AS (SELECT station, sum(uso) AS s FROM piv GROUP BY station)
SELECT piv.station,
       ('h' || lpad(CAST(piv.hora AS VARCHAR),2,'0') || '_' || piv.dtipo) AS feat,
       CASE WHEN tot.s > 0 THEN piv.uso / tot.s ELSE 0 END AS valor
FROM piv JOIN tot USING (station)
) TO '{GOLD/'station_profile_long.parquet'}' (FORMAT PARQUET)
""")
print(f"[gold] station_profile_long -> {GOLD/'station_profile_long.parquet'}")
print("[gold] OK")
