"""Etapa 6. Curvas ROC y PR, y efecto del umbral (probabilidades fuera de muestra)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score, precision_score, recall_score, f1_score)
from utils import *

X, y = cargar()
base = Pipeline([("prep", preprocesador()), ("rl", regresion())])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
p = cross_val_predict(base, X, y, cv=cv, method="predict_proba")[:, 1]

roc_auc, ap, prev = roc_auc_score(y, p), average_precision_score(y, p), y.mean()
print(f"ROC-AUC = {roc_auc:.3f} | PR-AUC = {ap:.3f} | referencia PR (prevalencia) = {prev:.3f}")

fpr, tpr, _ = roc_curve(y, p)
pre, rec, _ = precision_recall_curve(y, p)
umbrales = np.linspace(0.01, 0.6, 120)
P = [precision_score(y, p >= t, zero_division=0) for t in umbrales]
R = [recall_score(y, p >= t) for t in umbrales]
F = [f1_score(y, p >= t, zero_division=0) for t in umbrales]
t_mejor = float(umbrales[int(np.argmax(F))])
print(f"Umbral que maximiza F1: {t_mejor:.3f} (F1 = {max(F):.3f})")

morado, gris = "#5f259f", "#9aa5b1"
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
ax[0].plot(fpr, tpr, color=morado); ax[0].plot([0, 1], [0, 1], ":", color=gris)
ax[0].set(title=f"(a) ROC: AUC {roc_auc:.3f}", xlabel="1 − especificidad", ylabel="sensibilidad")
ax[1].plot(rec, pre, color=morado); ax[1].axhline(prev, ls=":", color=gris)
ax[1].set(title=f"(b) PR: AUC {ap:.3f}", xlabel="sensibilidad", ylabel="precisión", ylim=(0, 1))
ax[2].plot(umbrales, R, label="sensibilidad", color=morado)
ax[2].plot(umbrales, P, label="precisión", color="#e08a00"); ax[2].plot(umbrales, F, label="F1", color="#1f7a5a")
ax[2].axvline(0.5, ls=":", color=gris); ax[2].axvline(t_mejor, color="k", lw=1)
ax[2].set(title="(c) Efecto del umbral", xlabel="umbral t"); ax[2].legend(frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / "fig2_curvas.png", dpi=200); plt.close(fig)

# Figura 3: comparación de estrategias (sensibilidad y precisión)
t = pd.read_csv(TABLAS / "04_estrategias.csv", index_col=0)
fig, ax = plt.subplots(figsize=(7, 3.8)); x = np.arange(len(t)); w = 0.38
ax.bar(x - w/2, t["Sensibilidad"], w, label="Sensibilidad", color=morado)
ax.bar(x + w/2, t["Precisión"], w, label="Precisión", color="#e08a00")
ax.set_xticks(x); ax.set_xticklabels(t.index, rotation=15); ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(FIGS / "fig3_estrategias.png", dpi=200); plt.close(fig)
pd.DataFrame({"ROC_AUC": [roc_auc], "PR_AUC": [ap], "prevalencia": [prev], "umbral_F1": [t_mejor]}).round(3)\
  .to_csv(TABLAS / "05_curvas.csv", index=False)
