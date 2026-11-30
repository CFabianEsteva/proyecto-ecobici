"""
Fase 3 (Preparación) - capa SILVER.
Procesa los 22 CSV crudos UNO POR UNO (evita el bug de dialecto LF/CRLF del
lector multi-archivo de DuckDB): normaliza esquema, parsea fecha/hora, valida y
marca motivo de rechazo. Escribe un staging parquet por mes y de ahí deriva la
capa silver (aceptados, deduplicados) particionada por mes de retiro.
"""
import os
import duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_raw_dir() -> Path:
    env = os.environ.get("RAW_DIR")
    candidates = [Path(env)] if env else []
    candidates += [ROOT / "data" / "raw", ROOT]
    for d in candidates:
        if d and d.is_dir() and list(d.glob("20??-??.csv")):
            return d
    raise SystemExit("No encontré los CSV '20??-??.csv'. Colócalos en data/raw/ "
                     "o define RAW_DIR=/ruta/a/los/csv")


RAW = find_raw_dir()
SILVER = ROOT / "data" / "silver"
TMP = ROOT / "data" / "tmp"
STG = TMP / "staging"
for d in (SILVER, TMP, STG):
    d.mkdir(parents=True, exist_ok=True)

WIN_START = "2025-01-01"
WIN_END = "2026-11-01"  # exclusivo

con = duckdb.connect()
con.execute("PRAGMA memory_limit='6GB'")
con.execute(f"PRAGMA temp_directory='{TMP}'")
con.execute("PRAGMA threads=4")

COLS = ("{'c0':'VARCHAR','c1':'VARCHAR','c2':'VARCHAR','c3':'VARCHAR','c4':'VARCHAR',"
        "'c5':'VARCHAR','c6':'VARCHAR','c7':'VARCHAR','c8':'VARCHAR'}")


def stage_one(path: Path):
    month = path.name[:7]
    out = STG / f"{month}.parquet"
    con.execute(f"""
    COPY (
    WITH raw AS (
        SELECT
            '{month}' AS source_month,
            NULLIF(trim(c0), '')                                      AS genero_raw,
            TRY_CAST(TRY_CAST(c1 AS DOUBLE) AS INTEGER)               AS edad,
            NULLIF(trim(c2), '')                                      AS bici,
            CASE WHEN regexp_replace(trim(c3), '^0+', '') = ''
                 THEN NULL ELSE regexp_replace(trim(c3), '^0+', '') END AS est_retiro,
            CASE WHEN regexp_replace(regexp_replace(trim(c6), chr(13), ''), '^0+', '') = ''
                 THEN NULL ELSE regexp_replace(regexp_replace(trim(c6), chr(13), ''), '^0+', '') END AS est_arribo,
            TRY_STRPTIME(trim(c4) || ' ' || trim(c5), '%d/%m/%Y %H:%M:%S') AS retiro_ts,
            TRY_STRPTIME(trim(c7) || ' ' || regexp_replace(trim(c8), chr(13), ''), '%d/%m/%Y %H:%M:%S') AS arribo_ts
        FROM read_csv('{path}', all_varchar=true, header=false, skip=1, columns={COLS})
    )
    SELECT
        source_month, edad, bici, est_retiro, est_arribo, retiro_ts, arribo_ts,
        CASE WHEN genero_raw IS NULL OR genero_raw IN ('NULL','?') THEN 'ND' ELSE genero_raw END AS genero,
        CASE WHEN retiro_ts IS NOT NULL THEN date_diff('minute', retiro_ts, arribo_ts) END AS dur_min,
        CASE
            WHEN retiro_ts IS NULL OR arribo_ts IS NULL              THEN 'fecha_invalida'
            WHEN est_retiro IS NULL OR est_arribo IS NULL            THEN 'estacion_nula'
            WHEN arribo_ts < retiro_ts                               THEN 'arribo_antes_retiro'
            WHEN date_diff('minute', retiro_ts, arribo_ts) < 1       THEN 'duracion_menor_1min'
            WHEN date_diff('minute', retiro_ts, arribo_ts) > 1440    THEN 'duracion_mayor_24h'
            WHEN retiro_ts < TIMESTAMP '{WIN_START}'
              OR retiro_ts >= TIMESTAMP '{WIN_END}'                  THEN 'fuera_de_ventana'
            ELSE NULL
        END AS reject_reason
    FROM raw
    ) TO '{out}' (FORMAT PARQUET)
    """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    print(f"[stage] {month}: {n:,}")
    return n


files = sorted(RAW.glob("20??-??.csv"))
total = sum(stage_one(p) for p in files)
print(f"[stage] total staging: {total:,}")

STG_GLOB = str(STG / "*.parquet")

# Resumen de rechazos
rej = con.execute(f"""
    SELECT coalesce(reject_reason,'ACEPTADO') AS motivo, count(*) AS n
    FROM read_parquet('{STG_GLOB}') GROUP BY 1 ORDER BY n DESC
""").fetchall()
print("[silver] aceptados/rechazos:")
for motivo, n in rej:
    print(f"    {motivo:22s} {n:>12,}  ({100*n/total:5.2f}%)")
con.execute(f"""COPY (
    SELECT coalesce(reject_reason,'ACEPTADO') AS motivo, count(*) AS n
    FROM read_parquet('{STG_GLOB}') GROUP BY 1 ORDER BY n DESC
) TO '{SILVER/'rejects_summary.csv'}' (HEADER, DELIMITER ',')""")

# Duplicados exactos (republicaciones entre archivos)
dups = con.execute(f"""
    WITH k AS (
        SELECT retiro_ts, arribo_ts, est_retiro, est_arribo, bici, count(*) c
        FROM read_parquet('{STG_GLOB}') WHERE reject_reason IS NULL
        GROUP BY 1,2,3,4,5 HAVING count(*) > 1
    ) SELECT coalesce(sum(c-1),0) FROM k
""").fetchone()[0]
print(f"[silver] duplicados (exceso): {dups:,}")

# SILVER: aceptados, deduplicados, particionado por mes de retiro
con.execute(f"""
COPY (
    SELECT * EXCLUDE (reject_reason, rn), strftime(retiro_ts, '%Y-%m') AS anio_mes
    FROM (
        SELECT *, row_number() OVER (
            PARTITION BY retiro_ts, arribo_ts, est_retiro, est_arribo, bici ORDER BY source_month
        ) AS rn
        FROM read_parquet('{STG_GLOB}') WHERE reject_reason IS NULL
    ) WHERE rn = 1
) TO '{SILVER/'trips'}' (FORMAT PARQUET, PARTITION_BY (anio_mes), OVERWRITE_OR_IGNORE)
""")
acc = con.execute(f"SELECT count(*) FROM read_parquet('{SILVER}/trips/**/*.parquet')").fetchone()[0]
print(f"[silver] viajes aceptados y deduplicados: {acc:,} -> {SILVER/'trips'}")
