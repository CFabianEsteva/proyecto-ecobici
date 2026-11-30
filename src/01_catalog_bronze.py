"""
Fase 2 (Comprensión de los datos) + inicio de Preparación.
- Descarga el catálogo de estaciones desde GBFS (coordenadas, capacidad).
- Construye la bitácora bronze: metadatos y perfilado por archivo crudo.
Ejecutar con el intérprete del venv del proyecto.
"""
import csv
import hashlib
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "catalog"
BRONZE = ROOT / "data" / "bronze"
CATALOG.mkdir(parents=True, exist_ok=True)
BRONZE.mkdir(parents=True, exist_ok=True)

GBFS_STATION_INFO = "https://gbfs.mex.lyftbikes.com/gbfs/en/station_information.json"


def find_raw_dir() -> Path:
    """Ubica los 22 CSV: variable RAW_DIR, o data/raw/, o la raíz del proyecto."""
    env = os.environ.get("RAW_DIR")
    candidates = [Path(env)] if env else []
    candidates += [ROOT / "data" / "raw", ROOT]
    for d in candidates:
        if d and d.is_dir() and list(d.glob("20??-??.csv")):
            return d
    raise SystemExit("No encontré los CSV '20??-??.csv'. Colócalos en data/raw/ "
                     "o define RAW_DIR=/ruta/a/los/csv")


RAW = find_raw_dir()


def norm_id(s: str) -> str:
    s = (s or "").strip()
    return (s.lstrip("0") or "0") if s else ""


def download_catalog() -> int:
    out = CATALOG / "stations.csv"
    try:
        req = urllib.request.Request(GBFS_STATION_INFO, headers={"User-Agent": "mineria-proyecto"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
    except Exception as e:
        if out.exists():
            print(f"[catalog] sin internet ({e}); se conserva el catálogo existente {out}")
            return -1
        raise SystemExit(f"[catalog] no se pudo descargar GBFS y no hay catálogo previo: {e}")
    stations = data["data"]["stations"]
    rows = []
    for s in stations:
        rows.append({
            "station_key": norm_id(str(s.get("short_name", ""))),
            "short_name": s.get("short_name", ""),
            "station_id_gbfs": s.get("station_id", ""),
            "name": s.get("name", ""),
            "lat": s.get("lat", ""),
            "lon": s.get("lon", ""),
            "capacity": s.get("capacity", ""),
        })
    out = CATALOG / "stations.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (CATALOG / "gbfs_last_updated.txt").write_text(
        datetime.now(timezone.utc).isoformat() + f"  stations={len(rows)}\n"
    )
    print(f"[catalog] {len(rows)} estaciones -> {out}")
    return len(rows)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def profile_file(path: Path) -> dict:
    size = path.stat().st_size
    n_rows = 0
    crlf = False
    header = None
    # fecha_retiro min/max como texto dd/mm/aaaa -> comparamos por (aaaa,mm,dd)
    dmin = dmax = None
    # tipos observados en edad (entero vs decimal)
    edad_has_dot = False
    genders = set()
    with open(path, "rb") as fb:
        first = fb.readline()
        crlf = first.endswith(b"\r\n")
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh)
        header = next(r)
        idx = {name: i for i, name in enumerate(header)}
        gi = idx.get("Genero_Usuario")
        ei = idx.get("Edad_Usuario")
        fri = idx.get("Fecha_Retiro")
        for row in r:
            n_rows += 1
            if gi is not None and gi < len(row):
                if len(genders) < 20:
                    genders.add(row[gi])
            if ei is not None and ei < len(row) and "." in row[ei]:
                edad_has_dot = True
            if fri is not None and fri < len(row):
                v = row[fri]
                try:
                    d, m, y = v.split("/")
                    key = (int(y), int(m), int(d))
                    if dmin is None or key < dmin:
                        dmin = key
                    if dmax is None or key > dmax:
                        dmax = key
                except Exception:
                    pass

    def fmt(k):
        return f"{k[2]:02d}/{k[1]:02d}/{k[0]:04d}" if k else None

    return {
        "file": path.name,
        "size_bytes": size,
        "sha256": file_hash(path),
        "n_rows": n_rows,
        "line_ending": "CRLF" if crlf else "LF",
        "header": header,
        "edad_has_decimal": edad_has_dot,
        "genero_values": sorted(genders),
        "fecha_retiro_min": fmt(dmin),
        "fecha_retiro_max": fmt(dmax),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }


def main():
    download_catalog()
    files = sorted(RAW.glob("20??-??.csv"))
    log = []
    total = 0
    for p in files:
        real = p.resolve()
        prof = profile_file(real)
        total += prof["n_rows"]
        log.append(prof)
        print(f"[bronze] {prof['file']}: {prof['n_rows']:,} filas | {prof['line_ending']} | "
              f"edad_dec={prof['edad_has_decimal']} | genero={prof['genero_values']} | "
              f"{prof['fecha_retiro_min']}..{prof['fecha_retiro_max']}")
    out = BRONZE / "bronze_log.json"
    out.write_text(json.dumps({"total_rows": total, "n_files": len(files), "files": log},
                              ensure_ascii=False, indent=2))
    print(f"\n[bronze] {len(files)} archivos, {total:,} viajes -> {out}")


if __name__ == "__main__":
    main()
