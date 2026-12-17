"""Etapa 8. ADASYN: cómo decide cuántos datos sintéticos crear y si mejora al SMOTE.

Parte A: dificultad de cada productor positivo (proporción de vecinos de la clase mayoritaria)
         y cuántos sintéticos le tocan, calculado como lo define ADASYN.
Parte B: comparación Base / SMOTE / ADASYN con la misma validación cruzada.
Parte C: sensibilidad al número de vecinos (n_neighbors) de ADASYN.
El remuestreo va dentro del Pipeline: solo se aplica a los pliegues de entrenamiento.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import cross_validate
from utils import *

X, y = cargar()
cv = validacion()
K = 5

# ---------------- Parte A: mecanismo de ADASYN ----------------
Z = preprocesador().fit_transform(X)
Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
yv = y.to_numpy()
pos = np.where(yv == 1)[0]
nn = NearestNeighbors(n_neighbors=K + 1).fit(Z)
vecinos = nn.kneighbors(Z[pos], return_distance=False)[:, 1:]       # sin contarse a sí mismo
r = (yv[vecinos] == 0).mean(axis=1)                                   # proporción de vecinos mayoritarios
w = r / r.sum()                                                       # peso normalizado
G = int(round((yv == 0).sum() - (yv == 1).sum()))                     # sintéticos para balancear 1:1
g = np.round(w * G).astype(int)                                       # sintéticos por positivo

tabla_a = pd.Series({
    "positivos": len(pos),
    "positivos con 0 vecinos mayoritarios (r=0)": int((r == 0).sum()),
    "positivos con los 5 vecinos mayoritarios (r=1)": int((r == 1).sum()),
    "r promedio": round(r.mean(), 3),
    "sintéticos totales (G)": G,
    "máx. sintéticos a un solo positivo": int(g.max()),
    "positivos que reciben más de 30": int((g > 30).sum()),
})
tabla_a.to_csv(TABLAS / "07_adasyn_mecanismo.csv", header=["valor"])
print(tabla_a.to_string())

# Figura 4: dificultad de cada positivo en el plano de 2 componentes principales
P = PCA(n_components=2, random_state=SEMILLA).fit_transform(Z)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].scatter(P[yv == 0, 0], P[yv == 0, 1], s=6, c="#c9ced6", label="Mayoritaria (no capacitado)")
sc = ax[0].scatter(P[pos, 0], P[pos, 1], s=16, c=r, cmap="viridis_r", edgecolor="k", linewidth=.3,
                   label="Minoritaria (capacitado)")
cb = plt.colorbar(sc, ax=ax[0]); cb.set_label("r: proporción de vecinos mayoritarios")
ax[0].set_title("Dificultad de cada productor positivo"); ax[0].set_xlabel("Componente 1")
ax[0].set_ylabel("Componente 2"); ax[0].legend(fontsize=7, loc="best")
conteo = pd.Series(r).value_counts().sort_index()
ax[1].bar([f"{v:.1f}" for v in conteo.index], conteo.values, color="#3b6ea5")
ax[1].set_title("Positivos según r (K = 5)"); ax[1].set_xlabel("r"); ax[1].set_ylabel("Cantidad de positivos")
for i, v in enumerate(conteo.values):
    ax[1].text(i, v + 1, str(v), ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIGS / "fig4_adasyn_dificultad.png", dpi=150); plt.close()

# ---------------- Parte B: comparación ----------------
def pipe(muestreador=None):
    pasos = [("prep", preprocesador())]
    if muestreador is not None:
        pasos.append(("mues", muestreador))
    return Pipeline(pasos + [("rl", regresion())])

MODELOS = {"Base": pipe(),
           "SMOTE": pipe(SMOTE(random_state=SEMILLA)),
           "ADASYN": pipe(ADASYN(random_state=SEMILLA))}
filas = {}
for nombre, m in MODELOS.items():
    res = cross_validate(m, X, y, cv=cv, scoring=METRICAS, n_jobs=1)
    filas[nombre] = {k: res["test_" + k].mean() for k in METRICAS}
    filas[nombre]["F1 (desv. est.)"] = res["test_f1"].std()
    print(nombre, "listo")
tb = pd.DataFrame(filas).T.round(3)
tb.columns = ["Exactitud", "Exact. bal.", "Precisión", "Sensibilidad", "F1", "PR-AUC", "F1 desv. est."]
tb.to_csv(TABLAS / "08_adasyn_vs_smote.csv")
print(tb.to_string())

# ---------------- Parte C: sensibilidad a n_neighbors ----------------
filas = {}
for k in (3, 5, 10, 15):
    m = pipe(ADASYN(n_neighbors=k, random_state=SEMILLA))
    res = cross_validate(m, X, y, cv=cv, scoring=METRICAS, n_jobs=1)
    filas[f"ADASYN k={k}"] = {c: res["test_" + c].mean() for c in METRICAS}
tc = pd.DataFrame(filas).T.round(3)
tc.columns = ["Exactitud", "Exact. bal.", "Precisión", "Sensibilidad", "F1", "PR-AUC"]
tc.to_csv(TABLAS / "09_adasyn_vecinos.csv")
print(tc.to_string())

# Figura 5: comparación de métricas
fig, ax = plt.subplots(figsize=(7.5, 4.2))
cols = ["Sensibilidad", "Precisión", "F1", "PR-AUC"]
ancho = 0.26
for i, (nombre, color) in enumerate(zip(["Base", "SMOTE", "ADASYN"], ["#9aa5b1", "#3b6ea5", "#d9822b"])):
    ax.bar(np.arange(len(cols)) + (i - 1) * ancho, tb.loc[nombre, cols], ancho, label=nombre, color=color)
ax.axhline(y.mean(), ls="--", c="k", lw=.8); ax.text(3.45, y.mean() + .01, "prevalencia", fontsize=7, ha="right")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_ylim(0, 0.8)
ax.set_title("Base, SMOTE y ADASYN (validación cruzada estratificada repetida)"); ax.legend()
plt.tight_layout(); plt.savefig(FIGS / "fig5_adasyn_comparacion.png", dpi=150); plt.close()
