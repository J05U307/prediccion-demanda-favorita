# Predicción de la demanda de productos de supermercado

[![Pruebas](https://github.com/J05U307/prediccion-demanda-favorita/actions/workflows/pruebas.yml/badge.svg)](https://github.com/J05U307/prediccion-demanda-favorita/actions/workflows/pruebas.yml)

Proyecto del curso **Aprendizaje Estadístico** — Universidad Privada Antenor Orrego (2026-02).

**Integrantes:** Cusquisiban Alcantara, Josue · Marceliano Más, Yeral · Garcia Minga, Abraham Edson

**Aplicación web:** https://prediccion-demanda-favorita.streamlit.app/ · **Informe completo:** [docs/informe.md](docs/informe.md)

## Problema

Estimar las **unidades vendidas** (`unit_sales`) de un producto en una tienda y una fecha, para apoyar la
planificación de inventario. Es un problema de regresión supervisada sobre series de tiempo de ventas,
resuelto con un **Random Forest Regressor** (explorado en WEKA e implementado en Python con scikit-learn).

## Datos

Submuestra del dataset público
[Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting)
(Kaggle), usada con fines académicos:

- 3 tiendas (1 y 44 de Quito, 24 de Guayaquil) y los 80 productos con más unidades vendidas.
- Ventas diarias del 2015-11-01 al 2017-08-15; la historia anterior al 2016-01-01 solo sirve para calcular rezagos.
- **142 320 registros** útiles: entrenamiento hasta 2017-05-31 (124 080) y prueba desde 2017-06-01 (18 240).

El archivo [`data/muestra_favorita.csv.gz`](data/muestra_favorita.csv.gz) se generó con
[`scripts/generar_muestra.py`](scripts/generar_muestra.py) a partir de los archivos originales de Kaggle.

## Resultados (conjunto de prueba)

| Métrica | Random Forest | Mejor referencia sin aprendizaje |
|---|---|---|
| R² | **0.8720** | 0.7984 |
| MAE | **11.88** | 15.65 |
| RMSE | **28.45** | 35.70 |
| RMSLE | **0.5657** | 0.6512 |

- Hiperparámetros elegidos con **validación cruzada temporal** de 5 folds (`max_depth=14`, `min_samples_leaf=10`);
  R² promedio en validación: 0.8012 ± 0.0882.
- **Limitaciones:** submuestra de 3 tiendas y 80 productos; el RMSLE no alcanza la referencia de 0.40 planteada;
  el desempeño varía entre periodos. Fines académicos: no usar para decisiones reales de inventario.

## Estructura

```
data/        muestra de datos (csv.gz)
src/         features.py · train.py · tuning.py · predict.py · evaluate.py · reporte.py
models/      modelo exportado (rf_favorita.joblib), métricas y resultados de la búsqueda
app/         aplicación web en Streamlit
tests/       pruebas automáticas T1 a T6 (pytest, también en GitHub Actions)
notebooks/   cuaderno de Google Colab
docs/        informe del proyecto (Markdown) y figuras
weka/        script de WEKA y salida de la ejecución
scripts/     generación de la muestra desde los datos de Kaggle
```

## Ejecución local

Requiere Python 3.12.

```bash
git clone https://github.com/J05U307/prediccion-demanda-favorita.git
cd prediccion-demanda-favorita
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                                  # pruebas T1 a T6
streamlit run app/streamlit_app.py      # aplicación web en http://localhost:8501
```

Reproducir el modelo y la evaluación:

```bash
python -m src.tuning      # búsqueda de hiperparámetros (models/tuning.csv)
python -m src.train       # entrena y exporta models/rf_favorita.joblib
python -m src.reporte     # métricas y figuras de la evaluación (models/evaluacion.json, docs/img/)
```

## Informe en Word

El informe se mantiene en [`docs/informe.md`](docs/informe.md). El script lo convierte en un `.docx`
maquetado (portada, índices, tablas y figuras numeradas, encabezado y numeración de páginas). Si está
instalado ONLYOFFICE, lo usa para calcular los números de página de los índices. Requiere
`pip install -r requirements-dev.txt`:

```bash
python docs/generar_word.py    # -> docs/salida/informe.docx
```
