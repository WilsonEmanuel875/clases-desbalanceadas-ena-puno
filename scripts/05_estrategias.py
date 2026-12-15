"""Etapa 5. Cinco formas de tratar el desbalance, todas dentro de un Pipeline.

El remuestreo (submuestreo, SMOTE) está dentro del Pipeline de imbalanced-learn,
así que se aplica solo a los pliegues de entrenamiento (sin fuga de información).
"""
import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import cross_validate, TunedThresholdClassifierCV
from utils import *

X, y = cargar()
cv = validacion()

base = Pipeline([("prep", preprocesador()), ("rl", regresion())])
pesos = Pipeline([("prep", preprocesador()), ("rl", regresion(class_weight="balanced"))])
submu = Pipeline([("prep", preprocesador()), ("rus", RandomUnderSampler(random_state=SEMILLA)),
                  ("rl", regresion())])
smote = Pipeline([("prep", preprocesador()), ("smote", SMOTE(random_state=SEMILLA)),
                  ("rl", regresion())])
# El umbral se busca por validación cruzada interna (maximiza F1)
umbral = TunedThresholdClassifierCV(base, scoring="f1", cv=5, thresholds=100, random_state=SEMILLA)

ESTRATEGIAS = {"Base": base, "Pesos balanceados": pesos, "Submuestreo": submu,
               "SMOTE": smote, "Umbral ajustado": umbral}

if __name__ == "__main__":
    filas = {}
    for nombre, modelo in ESTRATEGIAS.items():
        r = cross_validate(modelo, X, y, cv=cv, scoring=METRICAS, n_jobs=1)
        filas[nombre] = {m: r["test_" + m].mean() for m in METRICAS}
        print(nombre, "listo")
    tabla = pd.DataFrame(filas).T.round(3)
    tabla.columns = ["Exactitud", "Exact. bal.", "Precisión", "Sensibilidad", "F1", "PR-AUC"]
    tabla.to_csv(TABLAS / "04_estrategias.csv")
    print(tabla.to_string())
    print(f"Referencia PR-AUC (prevalencia): {y.mean():.3f}")
