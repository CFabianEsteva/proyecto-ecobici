"""Fase 4 - Modelo descriptivo: agrupamiento de estaciones (k-medias)."""
import duckdb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"; CATALOG = ROOT / "catalog"; FIG = ROOT / "figures"
plt.rcParams.update({"figure.dpi":130,"savefig.dpi":150,"font.size":10,"axes.grid":True,
                     "grid.alpha":.3,"axes.spines.top":False,"axes.spines.right":False})
con = duckdb.connect()

# Perfil ancho: estación x 96 features = {retiro,arribo} x 24h x {lab,fde}.
# Separar retiros y arribos expone el balance origen/destino (clave en bikeshare).
# Se normaliza cada estación por su uso total (suma = 1) para comparar formas.
DH = str(GOLD / "demand_hourly.parquet")
base = con.execute(f"""
    SELECT station, hora,
           CASE WHEN es_finde THEN 'fde' ELSE 'lab' END AS dtipo,
           avg(retiros) AS retiro, avg(arribos) AS arribo
    FROM read_parquet('{DH}') GROUP BY station, hora, dtipo
""").df()
m = base.melt(id_vars=["station","hora","dtipo"], value_vars=["retiro","arribo"],
              var_name="tipo", value_name="uso")
m["feat"] = (m.tipo.str[0] + m.hora.map(lambda h: f"{int(h):02d}") + "_" + m.dtipo)
wide = m.pivot_table(index="station", columns="feat", values="uso", fill_value=0.0).sort_index(axis=1)
# Filtrar estaciones casi sin actividad (evita grupos degenerados de 1 estación).
tot_ev = con.execute(f"""SELECT station, sum(retiros)+sum(arribos) AS ev
                         FROM read_parquet('{DH}') GROUP BY station""").df().set_index("station").ev
MIN_EV = 1000
keep = tot_ev[tot_ev >= MIN_EV].index
wide = wide.loc[wide.index.intersection(keep)]
wide = wide.div(wide.sum(axis=1), axis=0)   # normalizar por estación
X = wide.values
print(f"[cluster] estaciones con >= {MIN_EV} eventos: {X.shape[0]}")
print(f"[cluster] estaciones: {X.shape[0]}, features: {X.shape[1]}")

# Elegir k por silueta (2..7)
scores = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    scores[k] = silhouette_score(X, km.labels_, sample_size=5000, random_state=42)
    print(f"[cluster] k={k} silhouette={scores[k]:.4f}")
# La silueta tiene su máximo en k=2 pero queda casi plana para k>=3: la partición
# gruesa no es informativa. Se fija k=4 para obtener perfiles interpretables
# (origen/destino de mañana, mixto y recreativo/fin de semana).
sil_best = max(scores, key=scores.get)
best_k = 4
print(f"[cluster] silueta máxima en k={sil_best}; se fija k={best_k} por interpretabilidad")

fig, ax = plt.subplots(figsize=(6,3.5))
ax.plot(list(scores), list(scores.values()), marker="o", color="#2b6cb0")
ax.axvline(best_k, ls="--", color="#dd6b20"); ax.set_xlabel("k"); ax.set_ylabel("silueta")
ax.set_title("Selección de k (coef. de silueta)")
fig.tight_layout(); fig.savefig(FIG/"07_cluster_silueta.png"); plt.close(fig)

km = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X)
wide = wide.copy(); wide["cluster"] = km.labels_

# Coordenadas
st = con.execute(f"SELECT CAST(station_key AS VARCHAR) station, name, lat, lon, capacity "
                 f"FROM read_csv('{CATALOG/'stations.csv'}', header=true)").df()
out = wide.reset_index()[["station","cluster"]].merge(st, on="station", how="left")
out.to_csv(GOLD/"station_clusters.csv", index=False)
print("[cluster] tamaños por grupo:\n", out.cluster.value_counts().sort_index().to_string())

# Perfiles medios por cluster (día hábil): retiros vs arribos
ret_cols = [c for c in wide.columns if isinstance(c,str) and c.startswith("r") and c.endswith("_lab")]
arr_cols = [c for c in wide.columns if isinstance(c,str) and c.startswith("a") and c.endswith("_lab")]
horas = [int(c[1:3]) for c in ret_cols]
cmap = plt.get_cmap("tab10")
fig, axes = plt.subplots(1, 2, figsize=(12,4.5), sharey=True)
for ax, cols, tit in [(axes[0], ret_cols, "Retiros"), (axes[1], arr_cols, "Arribos")]:
    for cl in sorted(wide.cluster.unique()):
        prof = wide[wide.cluster==cl][cols].mean().values
        ax.plot(horas, prof, marker="o", ms=3, color=cmap(cl),
                label=f"Grupo {cl} (n={int((out.cluster==cl).sum())})")
    ax.set_title(f"{tit} (día hábil)"); ax.set_xlabel("hora"); ax.set_xticks(range(0,24,3))
axes[0].set_ylabel("participación del uso"); axes[0].legend(fontsize=8)
fig.suptitle("Perfil horario medio por grupo"); fig.tight_layout()
fig.savefig(FIG/"08_cluster_perfiles.png"); plt.close(fig)

# Mapa por cluster
m = out.dropna(subset=["lat","lon"])
fig, ax = plt.subplots(figsize=(7,7))
for cl in sorted(m.cluster.unique()):
    s = m[m.cluster==cl]
    ax.scatter(s.lon, s.lat, s=18, color=cmap(cl), label=f"Grupo {cl}", alpha=.8)
ax.set_title("Cicloestaciones por grupo de uso"); ax.set_xlabel("lon"); ax.set_ylabel("lat")
ax.legend(fontsize=8); ax.set_aspect("equal", adjustable="datalim")
fig.tight_layout(); fig.savefig(FIG/"09_cluster_mapa.png"); plt.close(fig)
print("[cluster] OK")
