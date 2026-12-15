"""Etapa 3. Análisis exploratorio: desbalance y relación con los predictores."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import PROC, FIGS, TABLAS, RESPUESTA

df = pd.read_csv(PROC / "ena_puno_capacitacion.csv", dtype={c: str for c in
      ["sexo", "educacion", "lengua", "estado_civil", "region", "agricola", "pecuaria", "solicito_credito"]})
n = len(df); n_pos = int(df[RESPUESTA].sum()); n_neg = n - n_pos
resumen = pd.DataFrame({"n": [n], "positivos": [n_pos], "negativos": [n_neg],
                        "prevalencia": [round(n_pos / n, 4)], "razon_desbalance": [round(n_neg / n_pos, 1)],
                        "exactitud_trivial": [round(n_neg / n, 4)]})
resumen.to_csv(TABLAS / "01_desbalance.csv", index=False)
print(resumen.to_string(index=False))

# Figura 1: barras de las dos clases
fig, ax = plt.subplots(figsize=(4.5, 3.6))
ax.bar(["No recibió", "Recibió capacitación"], [n_neg, n_pos], color=["#9aa5b1", "#5f259f"])
for i, v in enumerate([n_neg, n_pos]):
    ax.text(i, v + 25, f"{v} ({v/n:.1%})", ha="center")
ax.set_ylabel("Productores (Puno, ENA 2025)"); ax.set_ylim(0, n_neg * 1.12)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / "fig1_desbalance.png", dpi=200); plt.close(fig)

# Tasa de capacitación según algunos predictores
tasas = []
for var in ["solicito_credito", "educacion", "sexo", "lengua"]:
    t = df.groupby(var)[RESPUESTA].agg(["size", "mean"]).reset_index()
    t.columns = ["categoria", "n", "tasa_capacitacion"]; t.insert(0, "variable", var)
    tasas.append(t)
pd.concat(tasas).round(4).to_csv(TABLAS / "02_tasa_por_variable.csv", index=False)
print(pd.concat(tasas).round(3).to_string(index=False))
print(df.groupby(RESPUESTA)[["anios_actividad", "n_parcelas", "superficie_ha", "edad"]].median())
