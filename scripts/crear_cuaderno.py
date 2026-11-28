"""Genera y ejecuta notebooks/proyecto_favorita_random_forest.ipynb.

El cuaderno no repite la lógica: llama a los módulos de src/, igual que la
aplicación web. Se ejecuta aquí para guardar las salidas, y en Google Colab
clona el repositorio y corre exactamente lo mismo.

Uso:  python scripts/crear_cuaderno.py   (requiere requirements-dev.txt)
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "notebooks" / "proyecto_favorita_random_forest.ipynb"
REPO = "https://github.com/J05U307/prediccion-demanda-favorita"

celdas = [
    ("md", f"""# Predicción de la demanda — Corporación Favorita

**Modelo:** Random Forest Regressor (aprendizaje supervisado, regresión) · **Variable objetivo:** `unit_sales`

Este cuaderno ejecuta el flujo completo del proyecto usando el código del repositorio
[{REPO.removeprefix('https://')}]({REPO}). La lógica vive en los módulos de `src/`
(los mismos que usa la aplicación web), así que el cuaderno, la aplicación y el informe muestran
exactamente los mismos resultados.

Flujo: carga y limpieza → ingeniería de características → separación temporal →
selección de hiperparámetros → entrenamiento → evaluación → predicción.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J05U307/prediccion-demanda-favorita/blob/main/notebooks/proyecto_favorita_random_forest.ipynb)"""),
    ("md", """## 1. Preparación del entorno

En Google Colab se clona el repositorio y se instalan las versiones fijadas en `requirements.txt`.
Si Colab pide **reiniciar el entorno** después de la instalación, hay que reiniciarlo y volver a
ejecutar esta celda."""),
    ("code", f"""import os, sys

if "google.colab" in sys.modules:                      # entorno Google Colab
    if not os.path.exists("prediccion-demanda-favorita"):
        !git clone -q {REPO}.git
    %cd prediccion-demanda-favorita
    !pip install -q -r requirements.txt
else:                                                  # ejecución local desde notebooks/
    if os.path.basename(os.getcwd()) == "notebooks":
        os.chdir("..")
sys.path.insert(0, os.getcwd())

import numpy as np, pandas as pd, sklearn
print("scikit-learn", sklearn.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)"""),
    ("md", """## 2. Carga y limpieza de la muestra

Submuestra documentada: 3 tiendas, 80 productos, ventas diarias del 2015-11-01 al 2017-08-15
(`data/muestra_favorita.csv.gz`). La limpieza reemplaza las devoluciones (`unit_sales < 0`) por 0."""),
    ("code", """from src.features import CSV_MUESTRA, cargar_muestra

crudo = pd.read_csv(CSV_MUESTRA, parse_dates=["date"])
print("Filas cargadas       :", len(crudo))
print("Devoluciones (< 0)   :", int((crudo["unit_sales"] < 0).sum()))
df = cargar_muestra()                                  # aplica la limpieza
print("Nulos                :", int(df.isna().sum().sum()))
print("Rango de fechas      :", df["date"].min().date(), "->", df["date"].max().date())
df.head()"""),
    ("md", """## 3. Ingeniería de características y separación temporal

Rezagos (`lag_1`, `lag_7`, `lag_14`) y promedios móviles (`ma_7`, `ma_14`, `ma_28`) por tienda-producto,
calculados siempre con información **anterior** a la fecha (`shift`), para evitar fuga de información.
Separación cronológica: entrenamiento hasta 2017-05-31 y prueba desde 2017-06-01."""),
    ("code", """from src.features import construir_dataset, separar, FEATURES

ds = construir_dataset(df)
train, test = separar(ds)
print(f"Filas útiles  : {len(ds):,}")
print(f"Entrenamiento : {len(train):,} ({train.date.min().date()} -> {train.date.max().date()})")
print(f"Prueba        : {len(test):,} ({test.date.min().date()} -> {test.date.max().date()})")
print("Variables     :", len(FEATURES))"""),
    ("md", """## 4. Selección de hiperparámetros (validación cruzada temporal)

Se compararon 12 configuraciones (`max_depth` × `min_samples_leaf`) con 5 folds de ventanas expansivas
de 60 días, usando **solo** el conjunto de entrenamiento. La búsqueda completa tarda varios minutos;
aquí se muestran sus resultados (`models/tuning.csv`). Para repetirla: `python -m src.tuning`."""),
    ("code", """from IPython.display import Image, display

tuning = pd.read_csv("models/tuning.csv")
tuning["max_depth"] = tuning["max_depth"].astype("object").where(tuning["max_depth"].notna(), "sin límite")
display(tuning[["max_depth", "min_samples_leaf", "cv_RMSLE", "cv_R2", "cv_R2_sd", "memoria_mb"]].round(4))
display(Image("docs/img/fig05-busqueda-hiperparametros.png"))"""),
    ("md", """## 5. Entrenamiento del modelo final

Configuración elegida: 100 árboles, `max_depth=14`, `min_samples_leaf=10`. El objetivo se entrena en escala
logarítmica (`log1p`) y las predicciones vuelven a unidades con `expm1`, truncadas en 0."""),
    ("code", """from src.train import PARAMS_FINAL, ejecutar

model, enc, m_test = ejecutar(PARAMS_FINAL, exportar=False)"""),
    ("md", """## 6. Evaluación completa

`src/reporte.py` calcula las métricas en entrenamiento y prueba, la validación cruzada, la comparación con
modelos de referencia, el error por segmento y los residuos, y genera las figuras del informe."""),
    ("code", """from src import reporte
reporte.main()"""),
    ("code", """for f in ["fig06-importancia-real-vs-predicho", "fig07-entrenamiento-vs-prueba", "fig08-validacion-cruzada",
          "fig09-linea-base", "fig10-error-segmentos", "fig11-residuos"]:
    display(Image(f"docs/img/{f}.png"))"""),
    ("md", """## 7. Predicción con el modelo exportado

Es la misma función que usa la aplicación web: una fecha del periodo de prueba frente a la venta real, y el
pronóstico del día siguiente al último dato (2017-08-16)."""),
    ("code", """from src.predict import Predictor

p = Predictor()
r = p.evaluar(44, 1503844, "2017-08-15")
print(f"2017-08-15 · tienda 44 · producto 1503844 -> predicción {r['prediccion']:.1f}, real {r['real']:.1f}")
for promo in (0, 1):
    r = p.pronosticar(44, 1503844, onpromotion=promo)
    lo, hi = r["rango"]
    print(f"2017-08-16 · promoción={promo} -> {r['prediccion']:.1f} (rango probable {lo:.1f} – {hi:.1f})")"""),
]

nb = nbf.v4.new_notebook()
nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                    "language_info": {"name": "python"}, "colab": {"provenance": []}})
nb.cells = [nbf.v4.new_markdown_cell(t) if k == "md" else nbf.v4.new_code_cell(t) for k, t in celdas]

SALIDA.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(SALIDA.parent)}}).execute()
nbf.write(nb, SALIDA)
print("Cuaderno ejecutado:", SALIDA.relative_to(RAIZ))
