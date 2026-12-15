"""Etapa 2. Limpieza y definición de la variable de respuesta.

Une los módulos por la llave (NSEGM, ID_PROD, UA), toma al productor
(P1102 = 1) del módulo 1100 y construye la base de modelado.
Clase positiva: recibió capacitación en los últimos 3 años (P701 = 1).
"""
import pandas as pd
from utils import RAW, PROC, LLAVE, RESPUESTA

ext = pd.read_csv(RAW / "cap700_extension.csv")
fin = pd.read_csv(RAW / "cap900_financieros.csv")
uni = pd.read_csv(RAW / "cap100a_unidad.csv")
prod = pd.read_csv(RAW / "cap1100_productor.csv")

# El módulo 1100 tiene una fila por integrante de la familia: se deja al productor
prod = prod[prod["P1102"] == 1]
assert not prod.duplicated(LLAVE).any(), "hay más de un productor por unidad"

df = (ext[LLAVE + ["NOMBREPV", "REGION", "P142_1", "P142_2", "P701"]]
      .merge(fin[LLAVE + ["P901"]], on=LLAVE, how="left", validate="1:1")
      .merge(uni[LLAVE + ["P101", "P102", "P104_SUP_ha"]], on=LLAVE, how="left", validate="1:1")
      .merge(prod[LLAVE + ["P1103", "P1104_A", "P1105", "P1106", "P1112"]],
             on=LLAVE, how="left", validate="1:1"))

df = df.rename(columns={
    "P101": "anios_actividad", "P102": "n_parcelas", "P104_SUP_ha": "superficie_ha",
    "P1104_A": "edad", "P1103": "sexo", "P1105": "educacion", "P1106": "lengua",
    "P1112": "estado_civil", "REGION": "region", "P142_1": "agricola",
    "P142_2": "pecuaria", "P901": "solicito_credito", "NOMBREPV": "provincia"})

# Respuesta: 1 = recibió capacitación, 0 = no
df[RESPUESTA] = (df["P701"] == 1).astype(int)
df = df.drop(columns=["P701"] + LLAVE)

# Datos faltantes: se reportan y las filas con vacíos se dejan fuera (son muy pocas)
faltantes = df.isna().sum()
print("Faltantes por columna:\n", faltantes[faltantes > 0])
antes = len(df)
df = df.dropna()
print(f"Filas: {antes} -> {len(df)} (se quitan {antes - len(df)})")

# Las categóricas se guardan como texto para que el codificador las trate como categorías
cat = ["sexo", "educacion", "lengua", "estado_civil", "region", "agricola",
       "pecuaria", "solicito_credito"]
for c in cat:
    df[c] = df[c].astype(int).astype(str)

df.to_csv(PROC / "ena_puno_capacitacion.csv", index=False)
print(df[RESPUESTA].value_counts().to_string())
