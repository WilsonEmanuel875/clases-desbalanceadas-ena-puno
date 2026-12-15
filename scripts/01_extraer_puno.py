"""Etapa 1. Obtención de datos.

Lee los módulos originales de la ENA 2025 (INEI, descargados en CSV) y guarda
solo las filas del departamento de Puno (CCDD = 21) y las columnas necesarias.
Así el repositorio pesa pocos MB y se puede reproducir sin bajar los módulos.

Uso (solo si quieres regenerar data/raw desde los módulos originales):
    python scripts/01_extraer_puno.py RUTA_A_LOS_MODULOS_DESCOMPRIMIDOS
"""
import sys
from pathlib import Path
import pandas as pd
from utils import RAW, DEPARTAMENTO

# archivo original -> columnas que se conservan
MODULOS = {
    "cap700_extension.csv": ("15_CAP700.csv",
        ["P701"]),
    "cap900_financieros.csv": ("17_CAP900.csv",
        ["P901", "P902"]),
    "cap100a_unidad.csv": ("01_CAP100A_01.csv",
        ["P101", "P102", "P104_SUP_ha"]),
    "cap1100_productor.csv": ("19_CAP1100.csv",
        ["P1102", "P1103", "P1104_A", "P1105", "P1106", "P1112"]),
}
BASE = ["CCDD", "NOMBREDD", "NOMBREPV", "NSEGM", "ID_PROD", "UA",
        "REGION", "P142_1", "P142_2", "FACTOR_PRODUCTOR"]

def buscar(origen: Path, nombre: str) -> Path:
    hallados = list(origen.rglob(nombre))
    if not hallados:
        sys.exit(f"No se encontró {nombre} dentro de {origen}")
    return hallados[0]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    origen = Path(sys.argv[1])
    for salida, (original, cols) in MODULOS.items():
        df = pd.read_csv(buscar(origen, original), low_memory=False)
        df = df[df["CCDD"] == DEPARTAMENTO]
        usar = [c for c in BASE + cols if c in df.columns]
        df[usar].to_csv(RAW / salida, index=False)
        print(f"{salida}: {len(df)} filas, {len(usar)} columnas")
