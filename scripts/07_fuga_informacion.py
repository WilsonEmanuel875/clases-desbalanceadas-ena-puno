"""Etapa 7. Fuga de información: SMOTE antes de validar (incorrecto) frente a SMOTE dentro del Pipeline."""
import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import cross_val_score
from utils import *

X, y = cargar()
cv = validacion()
prep = preprocesador()
rl = regresion()

# INCORRECTO: se crean casos sintéticos con TODOS los datos y luego se valida
X_s, y_s = SMOTE(random_state=SEMILLA).fit_resample(prep.fit_transform(X), y)
f1_mal = cross_val_score(rl, X_s, y_s, cv=cv, scoring="f1").mean()

# CORRECTO: SMOTE solo con el entrenamiento de cada pliegue, validando con datos reales
correcto = Pipeline([("prep", preprocesador()), ("smote", SMOTE(random_state=SEMILLA)), ("rl", regresion())])
f1_bien = cross_val_score(correcto, X, y, cv=cv, scoring="f1").mean()

res = pd.DataFrame({"procedimiento": ["SMOTE antes de validar (incorrecto)", "SMOTE dentro del Pipeline (correcto)"],
                    "F1": [round(f1_mal, 3), round(f1_bien, 3)]})
res.to_csv(TABLAS / "06_fuga.csv", index=False)
print(res.to_string(index=False))
