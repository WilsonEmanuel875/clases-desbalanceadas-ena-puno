"""Funciones y constantes comunes a todos los scripts."""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"
FIGS = RAIZ / "outputs" / "figuras"
TABLAS = RAIZ / "outputs" / "tablas"
SEMILLA = 1
DEPARTAMENTO = 21  # Puno

# Llave que identifica a cada unidad agropecuaria en todos los módulos
LLAVE = ["NSEGM", "ID_PROD", "UA"]

# Variable de respuesta: recibió capacitación (P701 = 1) en los últimos 3 años
RESPUESTA = "capacitacion"

NUMERICAS = ["anios_actividad", "n_parcelas", "superficie_ha", "edad"]
CATEGORICAS = ["sexo", "educacion", "lengua", "estado_civil", "region",
               "agricola", "pecuaria", "solicito_credito", "provincia"]

for carpeta in (PROC, FIGS, TABLAS):
    carpeta.mkdir(parents=True, exist_ok=True)


# ---------- Modelos y evaluación (usados en las etapas 4 a 7) ----------
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

COL_TEXTO = ["sexo", "educacion", "lengua", "estado_civil", "region", "agricola",
             "pecuaria", "solicito_credito"]


def cargar():
    """Lee la base de modelado; las categóricas se leen como texto."""
    df = pd.read_csv(PROC / "ena_puno_capacitacion.csv", dtype={c: str for c in COL_TEXTO})
    return df.drop(columns=RESPUESTA), df[RESPUESTA]


def preprocesador():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)])


def validacion(repeticiones=3):
    """5 pliegues estratificados, repetidos con distintas semillas (pocos positivos)."""
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeticiones, random_state=SEMILLA)


def regresion(**kw):
    return LogisticRegression(max_iter=2000, **kw)


METRICAS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "average_precision"]
