"""Fase 4/5 - Entrenamiento y evaluación de modelos predictivos de retiros."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"; FIG = ROOT / "figures"; REP = ROOT / "reports"
REP.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi":130,"savefig.dpi":150,"font.size":10,"axes.grid":True,
                     "grid.alpha":.3,"axes.spines.top":False,"axes.spines.right":False})

df = pd.read_parquet(GOLD / "modeling.parquet")
print(f"[train] filas {len(df):,}")

CAL = ["hora","dow","mes","es_finde","es_festivo","es_no_laboral",
       "hora_cos","hora_sin","dow_cos","dow_sin"]
LAGS = ["lag1","lag24","lag168"]
# one-hot de cluster para el perfil de estación
clu = pd.get_dummies(df["cluster"].astype(int), prefix="clu")
df = pd.concat([df, clu], axis=1)
PROF = list(clu.columns) + ["media_s","media_sdh"]

FEATS = {"A_calendario_rezagos": CAL + LAGS,
         "B_mas_perfil":          CAL + LAGS + PROF}

tr = df[df.is_train].copy(); te = df[~df.is_train].copy()
ytr, yte = tr["y"].values.astype("float32"), te["y"].values.astype("float32")
print(f"[train] train {len(tr):,} | test {len(te):,}")

def evalu(y, p):
    p = np.clip(p, 0, None)
    return (mean_absolute_error(y,p), np.sqrt(mean_squared_error(y,p)), r2_score(y,p))

rows = []
# Modelo de referencia: media histórica por estación, hora y día de la semana
mae,rmse,r2 = evalu(yte, te["media_sdh"].values)
rows.append(("Referencia (media s×h×dow)","-",mae,rmse,r2))
print(f"[baseline] MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")

preds = {}
def models():
    return {
        "Lineal":  LinearRegression(),
        "Árbol":   DecisionTreeRegressor(max_depth=14, min_samples_leaf=50, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.1,
                                subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                n_jobs=4, random_state=42),
    }

for cfg, feats in FEATS.items():
    Xtr = tr[feats].values.astype("float32"); Xte = te[feats].values.astype("float32")
    for name, mdl in models().items():
        mdl.fit(Xtr, ytr)
        p = mdl.predict(Xte)
        mae,rmse,r2 = evalu(yte, p)
        rows.append((name, cfg, mae, rmse, r2))
        preds[(name,cfg)] = np.clip(p,0,None)
        print(f"[{cfg}] {name:8s} MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.3f}")

res = pd.DataFrame(rows, columns=["modelo","config","MAE","RMSE","R2"])
res.to_csv(REP/"metrics.csv", index=False)
print("\n", res.to_string(index=False))

# ---- Figura: comparación de MAE por modelo y config ----
piv = res[res.config!="-"].pivot(index="modelo", columns="config", values="MAE")
fig, ax = plt.subplots(figsize=(8,4.2))
piv.plot(kind="bar", ax=ax, color=["#2b6cb0","#dd6b20"])
ax.axhline(res[res.modelo.str.startswith("Referencia")].MAE.iloc[0], ls="--", color="gray",
           label="Referencia")
ax.set_ylabel("MAE (retiros/hora)"); ax.set_title("MAE por modelo y configuración (prueba: ago–oct 2026)")
ax.set_xlabel(""); ax.legend(fontsize=8); plt.xticks(rotation=0)
fig.tight_layout(); fig.savefig(FIG/"10_mae_modelos.png"); plt.close(fig)

# ---- Mejor modelo: XGBoost B. Análisis de error ----
best = preds[("XGBoost","B_mas_perfil")]
te = te.assign(pred=best, ae=np.abs(best - yte))

# MAE por hora
g = te.groupby("hora").ae.mean()
fig, ax = plt.subplots(figsize=(8,3.8)); ax.plot(g.index, g.values, marker="o", color="#2b6cb0")
ax.set_title("MAE por hora del día (XGBoost B)"); ax.set_xlabel("hora"); ax.set_ylabel("MAE")
ax.set_xticks(range(0,24,2)); fig.tight_layout(); fig.savefig(FIG/"11_mae_por_hora.png"); plt.close(fig)

# MAE por cluster
g = te.groupby("cluster").ae.mean()
fig, ax = plt.subplots(figsize=(6,3.8)); ax.bar([f"G{int(c)}" for c in g.index], g.values, color="#2b6cb0")
ax.set_title("MAE por grupo de estación (XGBoost B)"); ax.set_ylabel("MAE")
fig.tight_layout(); fig.savefig(FIG/"12_mae_por_cluster.png"); plt.close(fig)

# Serie observado vs predicho para la estación más activa, primera semana de prueba
top = te.groupby("station").y.sum().idxmax()
s = te[te.station==top].sort_values("ts").head(24*7)
fig, ax = plt.subplots(figsize=(11,3.8))
ax.plot(s.ts.values, s.y.values, label="observado", color="#2b6cb0", lw=1.2)
ax.plot(s.ts.values, s.pred.values, label="XGBoost B", color="#dd6b20", lw=1.2)
ax.set_title(f"Retiros observados vs. predichos — estación {top} (1ª semana de prueba)")
ax.set_ylabel("retiros/hora"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"13_serie_obs_pred.png"); plt.close(fig)
print("[train] OK figuras y reports/metrics.csv")
