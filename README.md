# ADASYN y clases desbalanceadas con datos de la ENA 2025 (Puno)

Trabajo del curso **Ciencia de Datos 2026-II** (FINESI – UNA Puno, Ing. Fred Torres Cruz).
Autor: Edilberto Wilson Mamani Emanuel (código 230869). Subtema asignado: **ADASYN** (muestreo sintético adaptativo).

## Problema
¿Qué productores agropecuarios de Puno **recibieron capacitación** en los últimos 3 años?
Es un caso de clases desbalanceadas: solo **147 de 2 310 productores (6,4 %)** la recibieron
(razón de desbalance ≈ 14,7). Un modelo que siempre dice "no recibió" acierta el 93,6 %,
pero no detecta a nadie.

## Datos
- Fuente: INEI, **Encuesta Nacional Agropecuaria (ENA) 2025**, módulos de microdatos en CSV
  (https://proyectos.inei.gob.pe/microdatos/).
- Módulos usados: 1893 (unidad agropecuaria, CAP100A_01), 1907 (extensión agraria, CAP700),
  1909 (servicios financieros, CAP900) y 1911 (productor y familia, CAP1100).
- `data/raw/` contiene solo las filas de Puno (departamento 21) y las columnas necesarias.
  Los módulos completos pesan cientos de MB y no se suben.
- Variable de respuesta: `P701` (¿el personal recibió capacitación en los últimos 3 años?), 1 = sí.
- Predictores: años en la actividad, número de parcelas, superficie (ha), edad, sexo, educación,
  lengua materna y estado civil del productor, región natural, actividad agrícola y pecuaria,
  si solicitó crédito y provincia.

## Etapas (un script por etapa de ciencia de datos)
| Script | Etapa | Salida |
|---|---|---|
| `scripts/01_extraer_puno.py` | Obtención de datos | `data/raw/*.csv` |
| `scripts/02_construir_base.py` | Limpieza y variable de respuesta | `data/processed/ena_puno_capacitacion.csv` |
| `scripts/03_exploracion.py` | Análisis exploratorio | `outputs/figuras/fig1_*`, `outputs/tablas/01_*`, `02_*` |
| `scripts/04_modelo_base.py` | Modelo base y métricas | `outputs/tablas/03_modelo_base.csv` |
| `scripts/05_estrategias.py` | Pesos, submuestreo, SMOTE y umbral | `outputs/tablas/04_estrategias.csv` |
| `scripts/06_curvas.py` | Curvas ROC, PR y umbral | `outputs/figuras/fig2_*`, `fig3_*` |
| `scripts/07_fuga_informacion.py` | SMOTE antes de validar (error) | `outputs/tablas/06_fuga.csv` |
| `scripts/08_adasyn.py` | ADASYN: mecanismo, comparación con SMOTE y número de vecinos | `outputs/tablas/07_*`, `08_*`, `09_*`, `outputs/figuras/fig4_*`, `fig5_*` |

## Cómo reproducirlo (Windows, PowerShell o terminal de Positron)
```powershell
git clone <URL_DEL_REPOSITORIO>
cd <carpeta>
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/02_construir_base.py
python scripts/03_exploracion.py
python scripts/04_modelo_base.py
python scripts/05_estrategias.py
python scripts/06_curvas.py
python scripts/07_fuga_informacion.py
python scripts/08_adasyn.py
```
El paso 01 solo se necesita si quieres regenerar `data/raw` desde los módulos originales:
`python scripts/01_extraer_puno.py RUTA_A_LOS_MODULOS`.

## ADASYN (subtema asignado)
ADASYN (He, Bai, Garcia y Li, 2008) crea observaciones sintéticas de la clase minoritaria como SMOTE,
pero **reparte la cantidad según la dificultad de cada caso**:
1. Total a crear: `G = (m_mayor − m_menor) · β` (β = 1 deja las clases 1 a 1).
2. Para cada caso minoritario se buscan sus K vecinos más cercanos en todos los datos.
3. Dificultad: `r_i` = (vecinos de la clase mayoritaria) / K.
4. Se normaliza: `r̂_i = r_i / Σ r`.
5. Sintéticos para el caso i: `g_i = r̂_i · G`.
6. Cada sintético es `s = x_i + λ (x_z − x_i)`, con `x_z` un vecino minoritario al azar y λ en [0, 1].

Resultados con la ENA 2025 de Puno (validación cruzada estratificada 5 × 3, regresión logística,
remuestreo dentro del `Pipeline`):

| Estrategia | Exactitud | Sensibilidad | Precisión | F1 | PR-AUC |
|---|---|---|---|---|---|
| Base | 0,936 | 0,000 | 0,000 | 0,000 | 0,161 |
| SMOTE | 0,654 | 0,596 | 0,106 | 0,179 | 0,137 |
| ADASYN (K = 5) | 0,651 | 0,610 | 0,106 | 0,181 | 0,140 |

- 93 de los 147 casos positivos tienen sus 5 vecinos de la clase mayoritaria (r = 1); r promedio = 0,90.
  Como casi todos son igual de difíciles, ADASYN reparte los sintéticos casi igual que SMOTE
  (máximo 15 por caso) y el resultado es casi el mismo.
- Cambiar K (3, 5, 10, 15) deja el F1 entre 0,179 y 0,185.
- Limitaciones: da más peso a casos rodeados de la otra clase (pueden ser ruido) y las variables
  categóricas (0/1) se interpolan, lo que crea valores sin sentido.

## Método
- Validación cruzada **estratificada** de 5 pliegues repetida 3 veces (semillas distintas), porque
  hay pocos positivos.
- Todo el preprocesamiento y el remuestreo van dentro de un `Pipeline` de *imbalanced-learn*,
  así solo se aplican al entrenamiento de cada pliegue (sin fuga de información).
- Métricas: exactitud, exactitud balanceada, precisión, sensibilidad, F1 y PR-AUC
  (referencia: la prevalencia, 0,064).

## Resultados principales (Puno, ENA 2025)
| Estrategia | Exactitud | Sensibilidad | Precisión | F1 | PR-AUC |
|---|---|---|---|---|---|
| Trivial (siempre "no") | 0,936 | 0,000 | 0,000 | 0,000 | 0,064 |
| Base (regresión logística) | 0,936 | 0,000 | 0,000 | 0,000 | 0,161 |
| Pesos balanceados | 0,645 | 0,626 | 0,107 | 0,183 | 0,155 |
| Submuestreo | 0,605 | 0,678 | 0,103 | 0,179 | 0,133 |
| SMOTE | 0,654 | 0,596 | 0,106 | 0,179 | 0,137 |
| Umbral ajustado (maximiza F1) | 0,526 | 0,773 | 0,099 | 0,174 | 0,161 |

- La exactitud del modelo base es igual a la del trivial: el modelo no detecta a nadie.
- Las correcciones suben la sensibilidad (60–77 %) a cambio de más falsas alarmas (precisión ≈ 10 %).
- El poder de ordenar a los productores (PR-AUC) casi no cambia entre estrategias.
- **Fuga de información:** aplicar SMOTE antes de validar da F1 = 0,737; la evaluación correcta, 0,179.

Los números pueden variar un poco con otras versiones de las librerías.

## Limitaciones
- Solo hay 147 casos positivos y los predictores disponibles explican poco: la PR-AUC (≈ 0,16)
  es mayor que la prevalencia (0,064), pero está lejos de ser un detector confiable.
- No se usó el factor de expansión de la encuesta: los resultados describen la muestra, no la población.
- Es un análisis predictivo, no causal.

## Referencias
He et al. (2008), *ADASYN: Adaptive synthetic sampling approach for imbalanced learning*, IEEE IJCNN; Chawla et al. (2002); Elkan (2001); He y Garcia (2009); Lemaître et al. (2017);
Saito y Rehmsmeier (2015). INEI (2025). *Encuesta Nacional Agropecuaria 2025* [Microdatos].
