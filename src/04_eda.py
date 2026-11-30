"""Fase 2/5 - Análisis exploratorio. Genera figuras en figures/."""
import duckdb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"
SILVER = ROOT / "data" / "silver"
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
TRIPS = str(SILVER / "trips" / "**" / "*.parquet")
DH = str(GOLD / "demand_hourly.parquet")

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 150, "font.size": 10,
                     "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False,
                     "axes.spines.right": False})
C = "#2b6cb0"
con = duckdb.connect(); con.execute("PRAGMA threads=4")

def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, bbox_inches="tight"); plt.close(fig)
    print("[eda]", name)

# 1. Viajes por mes
df = con.execute(f"SELECT source_month m, count(*) n FROM read_parquet('{TRIPS}') GROUP BY 1 ORDER BY 1").df()
fig, ax = plt.subplots(figsize=(10,4))
ax.bar(df.m, df.n/1e6, color=C)
ax.set_title("Viajes por mes (silver)"); ax.set_ylabel("millones de viajes"); ax.set_xlabel("")
ax.set_xticks(range(len(df))); ax.set_xticklabels(df.m, rotation=90)
save(fig, "01_viajes_por_mes.png")

# 2. Perfil horario: retiros medios por hora, hábil vs finde
df = con.execute(f"""SELECT hora, es_finde, avg(retiros) r FROM read_parquet('{DH}')
                     GROUP BY 1,2 ORDER BY 1""").df()
fig, ax = plt.subplots(figsize=(9,4))
for key,lab,col in [(False,"Día hábil","#2b6cb0"),(True,"Fin de semana","#dd6b20")]:
    s = df[df.es_finde==key]
    ax.plot(s.hora, s.r, marker="o", ms=3, label=lab, color=col)
ax.set_title("Retiros medios por hora del día"); ax.set_xlabel("hora"); ax.set_ylabel("retiros medios / estación-hora")
ax.set_xticks(range(0,24,2)); ax.legend()
save(fig, "02_perfil_horario.png")

# 3. Viajes por día de la semana
df = con.execute(f"""SELECT dow, sum(retiros) r FROM read_parquet('{DH}') GROUP BY 1 ORDER BY 1""").df()
dias = ["Dom","Lun","Mar","Mié","Jue","Vie","Sáb"]
fig, ax = plt.subplots(figsize=(7,4))
ax.bar([dias[int(d)] for d in df.dow], df.r/1e6, color=C)
ax.set_title("Retiros por día de la semana"); ax.set_ylabel("millones")
save(fig, "03_viajes_por_dow.png")

# 4. Distribución de duración (min), recorte a 120
df = con.execute(f"SELECT dur_min FROM read_parquet('{TRIPS}') WHERE dur_min<=120 USING SAMPLE 500000 ROWS").df()
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df.dur_min, bins=60, color=C)
ax.set_title("Distribución de duración del viaje (≤120 min, muestra)"); ax.set_xlabel("minutos"); ax.set_ylabel("frecuencia")
save(fig, "04_duracion.png")

# 5. Top 15 estaciones por retiros
df = con.execute(f"""SELECT station, any_value(station_name) nm, sum(retiros) r
                     FROM read_parquet('{DH}') GROUP BY station ORDER BY r DESC LIMIT 15""").df()
lab = [f"{s} {str(n)[:24]}" if isinstance(n,str) else str(s) for s,n in zip(df.station, df.nm)]
fig, ax = plt.subplots(figsize=(9,5))
ax.barh(lab[::-1], (df.r/1e3)[::-1], color=C)
ax.set_title("Top 15 estaciones por retiros"); ax.set_xlabel("miles de retiros")
save(fig, "05_top_estaciones.png")

# 6. Heatmap hora x dow (retiros)
df = con.execute(f"""SELECT dow, hora, sum(retiros) r FROM read_parquet('{DH}') GROUP BY 1,2""").df()
M = np.zeros((7,24))
for _,row in df.iterrows(): M[int(row.dow), int(row.hora)] = row.r
fig, ax = plt.subplots(figsize=(10,3.6))
im = ax.imshow(M/1e3, aspect="auto", cmap="viridis")
ax.set_yticks(range(7)); ax.set_yticklabels(dias); ax.set_xticks(range(0,24,2)); ax.set_xticklabels(range(0,24,2))
ax.set_title("Retiros por hora y día de la semana (miles)"); ax.set_xlabel("hora")
fig.colorbar(im, ax=ax, shrink=.8)
save(fig, "06_heatmap_hora_dow.png")

print("[eda] OK")
