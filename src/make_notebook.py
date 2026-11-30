"""Genera notebooks/analisis.ipynb: recorrido COMPLETO y narrado del proyecto.

A diferencia de los scripts src/01-07 (que construyen los datos pero no los
muestran), este notebook enseña los datos de cada etapa: bitácora bronze,
filas crudas vs. limpias, tablas gold, perfiles, clusters, métricas y errores.
Requiere que el pipeline ya haya corrido (run_all.sh lo garantiza).
"""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

# ------------------------------------------------------------------ portada
md("""# Ecobici 2025–2026 · Perfiles de uso y predicción de la demanda horaria

**Minería de Datos — recorrido completo del proyecto (CRISP-DM + arquitectura medallion)**

Integrantes: Briones Sánchez Erick Alan (424074784) · Esteva Gallegos Carlos Fabián (423089497) · López Espinoza Ashley Yael (319129391)

## Pregunta de investigación
> *¿Qué perfiles de uso pueden descubrirse al agrupar las cicloestaciones de Ecobici según sus
> patrones horarios y semanales de retiros y arribos, y en qué medida incorporar esos perfiles,
> junto con variables de calendario, mejora la predicción de los retiros por estación y hora
> frente a un modelo de referencia?*

## Flujo del proyecto
Cada etapa toma como insumo el producto de la anterior:

| # | Etapa | Script | Producto |
|---|-------|--------|----------|
| 1 | **Bronze** — inventario/perfilado del dato crudo | `src/01` | `data/bronze/bronze_log.json` |
| 2 | **Silver** — limpieza, validación, deduplicación | `src/02` | `data/silver/trips/` (parquet) |
| 3 | **Gold** — tablas analíticas | `src/03` | `data/gold/*.parquet` |
| 4 | **EDA** — descripción de patrones | `src/04` | figuras |
| 5 | **Agrupamiento** k-medias (4 perfiles) | `src/05` | `station_clusters.csv` |
| 6 | **Tabla de modelado** | `src/06` | `modeling.parquet` |
| 7 | **Modelos + evaluación** | `src/07` | `reports/metrics.csv` |

> Este notebook **no reconstruye** los datos: los lee y los muestra. Para regenerarlos, `bash run_all.sh`.""")

code("""import json
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import Image, display

# Rutas (funciona ejecutado desde notebooks/ o desde la raíz del proyecto)
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
DATA, GOLD, FIG, REP = ROOT/'data', ROOT/'data'/'gold', ROOT/'figures', ROOT/'reports'
DH   = str(GOLD/'demand_hourly.parquet')        # demanda estación-hora
PF   = str(GOLD/'station_profile_long.parquet') # perfil por estación
MT   = str(GOLD/'modeling.parquet')             # tabla de modelado
TRIPS= str(DATA/'silver'/'trips'/'**'/'*.parquet')

con = duckdb.connect(); con.execute('PRAGMA threads=4')
plt.rcParams.update({'figure.dpi':110, 'font.size':10, 'axes.grid':True, 'grid.alpha':.3,
                     'axes.spines.top':False, 'axes.spines.right':False})
AZUL, NARANJA = '#2b6cb0', '#dd6b20'
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 200)
print('Proyecto en:', ROOT)""")

# ------------------------------------------------------------------ bronze
md("""---
# 1. Bronze — ¿qué recibimos y en qué estado?

La capa *bronze* **no modifica nada**: inventaría cada archivo crudo (huella SHA-256, tamaño,
número de filas) y lo *perfila* para diagnosticar problemas antes de limpiar. Abajo, la bitácora
real de los 22 archivos. Observa los hallazgos que motivaron la limpieza:

- `line_ending` cambia de **LF a CRLF** en 2026-06 (el `\\r` invisible de Windows ensucia la última columna),
- `edad_decimal` pasa a `True` en 2026 (la edad llega como `22.0` en vez de `22`),
- `genero` trae valores no uniformes (`?`, `NULL`),
- `fecha_min` revela retiros de **meses/años anteriores** dentro de cada archivo (viajes anómalos).""")

code("""bronze = json.loads((DATA/'bronze'/'bronze_log.json').read_text())
blog = pd.DataFrame(bronze['files'])[['file','n_rows','size_bytes','line_ending',
                                      'edad_has_decimal','genero_values',
                                      'fecha_retiro_min','fecha_retiro_max','sha256']]
blog['size_MB'] = (blog.size_bytes/1e6).round(1)
blog['sha256'] = blog.sha256.str[:10] + '…'     # huella abreviada
blog = blog.drop(columns='size_bytes').rename(columns={
    'n_rows':'filas','edad_has_decimal':'edad_decimal','genero_values':'genero',
    'fecha_retiro_min':'fecha_min','fecha_retiro_max':'fecha_max'})
print(f"{bronze['n_files']} archivos · {bronze['total_rows']:,} viajes crudos")
blog""")

# ------------------------------------------------------------------ silver
md("""---
# 2. Silver — limpieza y validación

Con el diagnóstico del bronze, la capa *silver* **unifica el esquema** (edad→entero, IDs de
estación sin ceros y como texto, se elimina el `\\r`, género homologado a `F/M/O/ND`, fecha+hora
unidas en un *timestamp* real) y aplica **reglas de validación** guardando el motivo de cada
rechazo — nada se borra en silencio.

### 2.1 Antes y después: la misma información, crudo vs. limpio""")

code("""# ANTES: primeras filas del CSV crudo tal como las publica Ecobici (todo texto)
import csv as _csv
raw_dir = (DATA/'raw') if list((DATA/'raw').glob('20??-??.csv')) else ROOT
raw_file = sorted(raw_dir.glob('20??-??.csv'))[0]
with open(raw_file, newline='', encoding='utf-8', errors='replace') as fh:
    rd = _csv.reader(fh); header = next(rd)
    crudo = pd.DataFrame([next(rd) for _ in range(5)], columns=header)
print('CRUDO —', raw_file.name, '(todo es texto: estación con ceros, fecha y hora separadas)')
crudo""")

code("""# DESPUÉS: mismas primeras filas ya en silver (tipos reales, timestamp, duración calculada)
silver_sample = con.execute(f'''
    SELECT genero, edad, bici, est_retiro, est_arribo, retiro_ts, arribo_ts, dur_min
    FROM read_parquet('{TRIPS}') WHERE source_month = '2025-01'
    ORDER BY retiro_ts LIMIT 5''').df()
print('SILVER — tipos correctos, estación sin ceros, duración en minutos ya derivada')
silver_sample""")

code("""# Esquema final de silver (columnas y tipos)
con.execute(f"DESCRIBE SELECT * FROM read_parquet('{TRIPS}') LIMIT 1").df()[['column_name','column_type']]""")

md("""### 2.2 Reporte de validación

Reglas aplicadas (en orden): fecha/hora interpretables → estaciones no nulas → arribo posterior
al retiro → duración entre 1 min y 24 h → retiro dentro de la ventana 2025-01 a 2026-10.
El resultado: **99.99 % aceptado**; los rechazos quedan contados con su motivo. Tampoco se
hallaron duplicados exactos entre archivos (no hubo republicaciones).""")

code("""rejects = pd.read_csv(DATA/'silver'/'rejects_summary.csv')
rejects['%'] = (100*rejects.n/rejects.n.sum()).round(4)
total_silver = con.execute(f"SELECT count(*) FROM read_parquet('{TRIPS}')").fetchone()[0]
print(f'Viajes aceptados y deduplicados en silver: {total_silver:,}')
rejects""")

code("""# Volumen mensual tras la limpieza (silver está particionado por mes de retiro)
mens = con.execute(f'''SELECT anio_mes, count(*) n FROM read_parquet('{TRIPS}')
                       GROUP BY 1 ORDER BY 1''').df()
fig, ax = plt.subplots(figsize=(11,3.5))
ax.bar(mens.anio_mes, mens.n/1e6, color=AZUL)
ax.set_title('Viajes limpios por mes (silver)'); ax.set_ylabel('millones')
plt.xticks(rotation=90); plt.tight_layout(); plt.show()
mens.describe().loc[['min','mean','max']].rename(columns={'n':'viajes/mes'}).round(0)""")

# ------------------------------------------------------------------ gold
md("""---
# 3. Gold — las tablas analíticas

El silver tiene **una fila por viaje**; los modelos necesitan **demanda por estación y hora**.
En gold cada viaje se desdobla en dos eventos (retiro en el origen, arribo en el destino) y se
cuentan por estación-hora, sobre una **rejilla completa** (se incluyen las horas con 0 viajes,
dentro de la vigencia de cada estación) con calendario y festivos.

### 3.1 `demand_hourly` — demanda por estación y hora

Ejemplo real: la estación más usada del sistema, **271-272 (Buenavista)**, un lunes.
Observa el pico de retiros a las 8:00 y el `flujo_neto` muy negativo (salen muchas más
bicis de las que llegan → estación de *origen* matutino), y cómo la madrugada existe con ceros.""")

code("""print('Esquema:')
display(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{DH}') LIMIT 1").df()[['column_name','column_type']])
n_dh  = con.execute(f"SELECT count(*) FROM read_parquet('{DH}')").fetchone()[0]
n_st  = con.execute(f"SELECT count(DISTINCT station) FROM read_parquet('{DH}')").fetchone()[0]
pct_0 = con.execute(f"SELECT round(100.0*sum(CASE WHEN retiros=0 THEN 1 END)/count(*),1) FROM read_parquet('{DH}')").fetchone()[0]
print(f'{n_dh:,} filas estación-hora · {n_st} estaciones · {pct_0}% de horas con 0 retiros (la rejilla completa)')""")

code("""con.execute(f'''SELECT station, ts, retiros, arribos, flujo_neto, hora, dow, es_finde, es_festivo, capacity
    FROM read_parquet('{DH}')
    WHERE station='271-272' AND ts BETWEEN '2026-08-03 02:00' AND '2026-08-03 11:00'
    ORDER BY ts''').df()""")

md("""### 3.2 `station_profile` — la “huella” de cada estación

Para agrupar estaciones se construye un **perfil normalizado**: 96 variables =
{retiro, arribo} × 24 horas × {día hábil, fin de semana}, divididas entre el uso total de la
estación (suman 1). Así se compara la **forma** del uso, no el volumen. Abajo, el perfil de
Buenavista: su hora dominante es la tarde (h18) y casi todo su uso es entre semana.""")

code("""prof = con.execute(f"SELECT * FROM read_parquet('{PF}') WHERE station='271-272'").df()
print('Suma del perfil (debe ser 1):', round(prof.valor.sum(), 4))
top = prof.sort_values('valor', ascending=False).head(8)
display(top)
# Forma del perfil en día hábil
lab = prof[prof.feat.str.endswith('_lab')].copy()
lab['hora'] = lab.feat.str[1:3].astype(int)
fig, ax = plt.subplots(figsize=(9,3.2))
ax.plot(lab.groupby('hora').valor.sum().index, lab.groupby('hora').valor.sum().values,
        marker='o', ms=3, color=AZUL)
ax.set_title('Perfil de la estación 271-272 Buenavista (día hábil, uso normalizado)')
ax.set_xlabel('hora'); ax.set_ylabel('participación'); ax.set_xticks(range(0,24,2))
plt.tight_layout(); plt.show()""")

# ------------------------------------------------------------------ EDA
md("""---
# 4. Análisis exploratorio

Con las tablas gold, primero **describimos** los datos antes de modelar. Todas las gráficas se
calculan aquí mismo desde los parquet. Los hallazgos reproducen lo reportado oficialmente por
SEMOVI, lo que valida la integración.

### 4.1 Perfil horario: tres picos entre semana, mediodía en fin de semana""")

code("""df = con.execute(f'''SELECT hora, es_finde, avg(retiros) r FROM read_parquet('{DH}')
                     GROUP BY 1,2 ORDER BY 1''').df()
fig, ax = plt.subplots(figsize=(9,3.6))
for k, lab_, col in [(False,'Día hábil',AZUL), (True,'Fin de semana',NARANJA)]:
    s = df[df.es_finde==k]; ax.plot(s.hora, s.r, marker='o', ms=3, label=lab_, color=col)
ax.set_title('Retiros medios por hora del día'); ax.set_xlabel('hora')
ax.set_ylabel('retiros medios / estación-hora'); ax.set_xticks(range(0,24,2)); ax.legend()
plt.tight_layout(); plt.show()
df.pivot(index='hora', columns='es_finde', values='r').round(2).rename(
    columns={False:'hábil', True:'finde'})""")

md("### 4.2 Día de la semana y duración del viaje")

code("""dias = ['Dom','Lun','Mar','Mié','Jue','Vie','Sáb']
dw = con.execute(f"SELECT dow, sum(retiros) r FROM read_parquet('{DH}') GROUP BY 1 ORDER BY 1").df()
dur = con.execute(f"SELECT dur_min FROM read_parquet('{TRIPS}') WHERE dur_min<=120 USING SAMPLE 300000 ROWS").df()
fig, axes = plt.subplots(1, 2, figsize=(12,3.5))
axes[0].bar([dias[int(d)] for d in dw.dow], dw.r/1e6, color=AZUL)
axes[0].set_title('Retiros por día de la semana'); axes[0].set_ylabel('millones')
axes[1].hist(dur.dur_min, bins=60, color=AZUL)
axes[1].set_title('Duración del viaje (≤120 min, muestra)'); axes[1].set_xlabel('minutos')
plt.tight_layout(); plt.show()
print(f'Duración mediana: {dur.dur_min.median():.0f} min · promedio: {dur.dur_min.mean():.1f} min')""")

md("### 4.3 Concentración de la demanda: top estaciones y mapa de calor hora × día")

code("""top15 = con.execute(f'''SELECT station, any_value(station_name) nombre, sum(retiros) retiros
    FROM read_parquet('{DH}') GROUP BY station ORDER BY retiros DESC LIMIT 15''').df()
hm = con.execute(f"SELECT dow, hora, sum(retiros) r FROM read_parquet('{DH}') GROUP BY 1,2").df()
M = np.zeros((7,24))
for _, rw in hm.iterrows(): M[int(rw.dow), int(rw.hora)] = rw.r
fig, axes = plt.subplots(1, 2, figsize=(13,4), gridspec_kw={'width_ratios':[1,1.3]})
lbl = [f"{s} {str(n)[:22]}" for s, n in zip(top15.station, top15.nombre)]
axes[0].barh(lbl[::-1], (top15.retiros/1e3)[::-1], color=AZUL)
axes[0].set_title('Top 15 estaciones por retiros'); axes[0].set_xlabel('miles')
im = axes[1].imshow(M/1e3, aspect='auto', cmap='viridis')
axes[1].set_yticks(range(7)); axes[1].set_yticklabels(dias); axes[1].set_xticks(range(0,24,2))
axes[1].set_title('Retiros por hora y día (miles)'); axes[1].set_xlabel('hora')
plt.colorbar(im, ax=axes[1], shrink=.85); plt.tight_layout(); plt.show()
top15""")

# ------------------------------------------------------------------ clustering
md("""---
# 5. Modelo descriptivo — agrupamiento de estaciones (k-medias)

**Primera mitad de la pregunta:** *¿qué perfiles de uso existen?* Es aprendizaje **no
supervisado**: nadie etiquetó las estaciones; k-medias las agrupa por la similitud de sus 96
variables de perfil. Se excluyen estaciones con < 1 000 eventos (evita grupos degenerados).

### 5.1 Elección de k con el coeficiente de silueta

La silueta mide qué tan compactos y separados quedan los grupos. Su máximo está en k=2, pero la
curva queda casi plana desde k=3: la partición en 2 es demasiado gruesa para interpretarse, así
que se fija **k=4**.""")

code("""from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Reconstruir la matriz de perfiles 96-D exactamente como src/05
base = con.execute(f'''SELECT station, hora,
        CASE WHEN es_finde THEN 'fde' ELSE 'lab' END dtipo,
        avg(retiros) retiro, avg(arribos) arribo
    FROM read_parquet('{DH}') GROUP BY 1,2,3''').df()
m_ = base.melt(id_vars=['station','hora','dtipo'], value_vars=['retiro','arribo'],
               var_name='tipo', value_name='uso')
m_['feat'] = m_.tipo.str[0] + m_.hora.map(lambda h: f'{int(h):02d}') + '_' + m_.dtipo
wide = m_.pivot_table(index='station', columns='feat', values='uso', fill_value=0.0).sort_index(axis=1)
ev = con.execute(f"SELECT station, sum(retiros)+sum(arribos) ev FROM read_parquet('{DH}') GROUP BY 1").df().set_index('station').ev
wide = wide.loc[wide.index.intersection(ev[ev>=1000].index)]
wide = wide.div(wide.sum(axis=1), axis=0)
X = wide.values
print(f'Matriz de perfiles: {X.shape[0]} estaciones × {X.shape[1]} variables')

scores = {}
for k in range(2, 8):
    km_ = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    scores[k] = silhouette_score(X, km_.labels_, sample_size=5000, random_state=42)
sil = pd.Series(scores, name='silueta')
fig, ax = plt.subplots(figsize=(6,3))
ax.plot(sil.index, sil.values, marker='o', color=AZUL); ax.axvline(4, ls='--', color=NARANJA)
ax.set_xlabel('k'); ax.set_ylabel('coef. de silueta'); ax.set_title('Selección de k')
plt.tight_layout(); plt.show()
sil.round(4).to_frame()""")

md("""### 5.2 Los cuatro grupos y su interpretación

Los grupos se distinguen por el **balance retiros/arribos** a lo largo del día. El grupo con el
gran pico de *arribos* a las 8–9 h es el de **destino de mañana** (oficinas/escuelas); su espejo,
con retiros matutinos y arribos vespertinos, es **residencial/origen**; el resto son **mixtas**.""")

code("""clusters = pd.read_csv(GOLD/'station_clusters.csv', dtype={'station':str})
print('Estaciones por grupo:'); display(clusters.cluster.value_counts().sort_index().to_frame('estaciones'))

wide_c = wide.copy(); wide_c['cluster'] = clusters.set_index('station').cluster.reindex(wide.index).values
ret_cols = [c for c in wide.columns if c.startswith('r') and c.endswith('_lab')]
arr_cols = [c for c in wide.columns if c.startswith('a') and c.endswith('_lab')]
horas = [int(c[1:3]) for c in ret_cols]
cmap = plt.get_cmap('tab10')
fig, axes = plt.subplots(1, 2, figsize=(12,4), sharey=True)
for ax, cols, tit in [(axes[0], ret_cols, 'Retiros'), (axes[1], arr_cols, 'Arribos')]:
    for cl in sorted(wide_c.cluster.dropna().unique()):
        p = wide_c[wide_c.cluster==cl][cols].mean().values
        n = int((wide_c.cluster==cl).sum())
        ax.plot(horas, p, marker='o', ms=3, color=cmap(int(cl)), label=f'Grupo {int(cl)} (n={n})')
    ax.set_title(f'{tit} (día hábil)'); ax.set_xlabel('hora'); ax.set_xticks(range(0,24,3))
axes[0].set_ylabel('participación del uso'); axes[0].legend(fontsize=8)
plt.suptitle('Perfil horario medio por grupo'); plt.tight_layout(); plt.show()""")

md("""### 5.3 Validación espacial

El algoritmo **no conoce la ubicación** de las estaciones — solo sus horarios. Que los grupos se
ordenen geográficamente (destino laboral al poniente, residencial en la periferia, mixtas en el
centro) valida que los perfiles capturan movilidad real. Esta es la respuesta a la primera mitad
de la pregunta: **sí existen perfiles de uso diferenciados y coherentes con la ciudad.**""")

code("""mm = clusters.dropna(subset=['lat','lon'])
fig, ax = plt.subplots(figsize=(6.5,6.5))
for cl in sorted(mm.cluster.unique()):
    s = mm[mm.cluster==cl]
    ax.scatter(s.lon, s.lat, s=16, color=cmap(int(cl)), label=f'Grupo {int(cl)}', alpha=.8)
ax.set_title('Cicloestaciones por grupo de uso'); ax.set_xlabel('lon'); ax.set_ylabel('lat')
ax.legend(fontsize=8); ax.set_aspect('equal', adjustable='datalim')
plt.tight_layout(); plt.show()
# Muestra de la asignación estación → grupo
clusters.head(8)""")

# ------------------------------------------------------------------ modeling
md("""---
# 6. Modelo predictivo — ¿cuánto ayuda el perfil a predecir?

**Segunda mitad de la pregunta.** La tarea es supervisada: predecir los **retiros** de cada
estación en cada hora.

### 6.1 La tabla de modelado

Cada fila es una estación-hora con su objetivo `y` (retiros) y sus variables: calendario (incluida
la codificación cíclica seno/coseno de la hora), **rezagos** (`lag1`, `lag24`, `lag168` = la hora,
el día y la semana anteriores), medias históricas y el **grupo** de la estación. Para evitar
*data leakage*, las medias históricas se calcularon solo con el tramo de entrenamiento.""")

code("""n_all, n_tr, n_te = con.execute(f'''SELECT count(*),
    count(*) FILTER (WHERE is_train), count(*) FILTER (WHERE NOT is_train)
    FROM read_parquet('{MT}')''').fetchone()
print(f'{n_all:,} filas · entrenamiento (≤ jul-2026): {n_tr:,} · prueba (ago–oct 2026): {n_te:,}')
con.execute(f'''SELECT station, ts, y, hora, dow, es_festivo, lag1, lag24, lag168,
        round(media_sdh,2) media_sdh, cluster, is_train
    FROM read_parquet('{MT}') WHERE station='271-272'
    AND ts BETWEEN '2026-08-03 07:00' AND '2026-08-03 10:00' ORDER BY ts''').df()""")

md("""### 6.2 Evaluación honesta y resultados

- **Validación temporal:** se entrena con el pasado (hasta jul-2026) y se evalúa sobre meses que
  el modelo nunca vio (ago–oct 2026). Partir al azar sería hacer trampa.
- **Modelo de referencia:** la media histórica por estación × hora × día de la semana — simple
  pero exigente, porque ya conoce la identidad de cada estación.
- **Configuraciones:** **A** = calendario + rezagos; **B** = A + perfil de estación. Comparar A
  vs. B aísla exactamente cuánto aporta el perfil.
- **Métricas:** MAE (error promedio en retiros/hora), RMSE (castiga errores grandes),
  R² (fracción de la variación explicada).""")

code("""met = pd.read_csv(REP/'metrics.csv').round(3)
display(met)
piv = met[met.config!='-'].pivot(index='modelo', columns='config', values='MAE')
ref = met[met.modelo.str.startswith('Referencia')].MAE.iloc[0]
fig, ax = plt.subplots(figsize=(7.5,3.6))
piv.plot(kind='bar', ax=ax, color=[AZUL, NARANJA])
ax.axhline(ref, ls='--', color='gray', label=f'Referencia ({ref:.2f})')
ax.set_ylabel('MAE (retiros/hora)'); ax.set_title('MAE por modelo y configuración — prueba ago–oct 2026')
ax.set_xlabel(''); ax.legend(fontsize=8); plt.xticks(rotation=0); plt.tight_layout(); plt.show()""")

md("""**Lectura.** La configuración A (sin saber qué estación es) apenas iguala a la referencia.
Al añadir el **perfil de estación** (B), *todos* los modelos superan la referencia; el mejor es
**XGBoost B**: MAE 1.53 → **1.44** (−6 %), RMSE 2.72 → **2.44** (−10 %), R² 0.63 → **0.70**.

> **Respuesta a la segunda mitad de la pregunta: sí, y de forma medible.** El salto entre A y B
> — idénticos salvo por el perfil — demuestra que la mejora proviene de conocer el tipo de uso de
> cada estación, el mismo que descubrió el agrupamiento.""")

# ------------------------------------------------------------------ errores
md("""---
# 7. Evaluación de errores — ¿dónde se equivoca el mejor modelo?

Analizamos los errores de XGBoost B en tres cortes (figuras generadas por `src/07`, donde se
calculan las predicciones):

- **Por hora:** el error crece en las horas pico — donde hay más que predecir.
- **Por grupo:** mayor en los grupos más demandados (volúmenes grandes ⇒ errores absolutos mayores).
- **Caso Buenavista:** el modelo sigue muy bien el ritmo diario pero **subestima los picos
  extremos** (observa 120–145 retiros/hora, predice ≈90). No es un error aleatorio: es la
  **censura** de la demanda — cuando la estación se vacía, los retiros imposibles no se registran,
  así que el modelo aprende de conteos ya recortados. Predice bien la demanda *registrada*, que
  es un piso de la demanda *real*.""")

code("""for f, cap in [('11_mae_por_hora.png','MAE por hora del día (XGBoost B)'),
               ('12_mae_por_cluster.png','MAE por grupo de estación (XGBoost B)'),
               ('13_serie_obs_pred.png','Observado vs. predicho — estación 271-272, 1ª semana de prueba')]:
    print(cap); display(Image(str(FIG/f)))""")

code("""# Verificación inline con los datos de la tabla de modelado: error del MODELO DE
# REFERENCIA por hora en el conjunto de prueba (misma forma que la figura de XGBoost)
bh = con.execute(f'''SELECT hora, avg(abs(y - media_sdh)) mae_ref
    FROM read_parquet('{MT}') WHERE NOT is_train GROUP BY 1 ORDER BY 1''').df()
fig, ax = plt.subplots(figsize=(8,3))
ax.plot(bh.hora, bh.mae_ref, marker='o', color='gray')
ax.set_title('MAE del modelo de referencia por hora (prueba) — mismo patrón: pico = más error')
ax.set_xlabel('hora'); ax.set_ylabel('MAE'); ax.set_xticks(range(0,24,2))
plt.tight_layout(); plt.show()""")

# ------------------------------------------------------------------ conclusiones
md("""---
# 8. Conclusiones

**La pregunta de investigación tenía dos partes y ambas quedan respondidas:**

1. **¿Qué perfiles de uso pueden descubrirse?** Cuatro perfiles claros: estaciones de **destino de
   mañana** (oficinas/escuelas, al poniente), **residenciales/origen** (periferia) y dos tipos de
   **mixtas** (centro). El algoritmo no conocía la ubicación y aun así los grupos se ordenan
   geográficamente: capturan movilidad real.
2. **¿En qué medida mejoran la predicción?** De forma medible: añadir el perfil a calendario y
   rezagos lleva al mejor modelo (XGBoost) de R² 0.63 a **0.70** y de MAE 1.53 a **1.44**
   retiros/hora frente al modelo de referencia. La comparación controlada A vs. B demuestra que la
   mejora proviene específicamente del perfil.

**En conjunto:** los perfiles no solo describen el sistema — también lo predicen mejor, y señalan
dónde faltarán bicicletas (grupos de origen) frente a dónde se saturarán (grupos de destino): la
información que necesita una estrategia de redistribución.

**Limitación principal:** los datos miden demanda *observada*, no real (censura en estaciones
vacías/llenas), lo que explica la subestimación de los picos. **Trabajo futuro:** modelar la
censura explícitamente y evaluar el efecto de la ampliación anunciada de la red (687 → 1,111
estaciones).

---
*Pipeline reproducible: `bash run_all.sh` · Informe: `reports/informe.pdf` · Código: `src/01`–`07`*""")

nb["cells"] = C
out = ROOT / "notebooks" / "analisis.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, str(out))
print("escrito", out)
