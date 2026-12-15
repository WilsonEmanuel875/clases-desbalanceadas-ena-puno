"""Etapa 4. Modelo base y métricas con validación estratificada."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from utils import *

X, y = cargar()
cv = validacion()

def evaluar(modelo):
    r = cross_validate(modelo, X, y, cv=cv, scoring=METRICAS, n_jobs=1)
    return {m: r["test_" + m].mean() for m in METRICAS}

trivial = Pipeline([("prep", preprocesador()), ("m", DummyClassifier(strategy="most_frequent"))])
base = Pipeline([("prep", preprocesador()), ("rl", regresion())])

tabla = pd.DataFrame({"Trivial (siempre 'no')": evaluar(trivial),
                      "Regresión logística base": evaluar(base)}).T.round(3)
tabla.columns = ["Exactitud", "Exact. bal.", "Precisión", "Sensibilidad", "F1", "PR-AUC"]
tabla.to_csv(TABLAS / "03_modelo_base.csv")
print(tabla.to_string())
print(f"Prevalencia (referencia PR-AUC): {y.mean():.3f}")
