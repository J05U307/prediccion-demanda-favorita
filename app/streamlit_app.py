"""Aplicación web del sistema de predicción de demanda (Corporación Favorita).

Ejecutar:  streamlit run app/streamlit_app.py
"""
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.predict import EntradaInvalida, Predictor  # noqa: E402

REPO = "https://github.com/J05U307/prediccion-demanda-favorita"
IMG = RAIZ / "docs" / "img"

st.set_page_config(page_title="Predicción de demanda · Favorita", page_icon="🛒", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_predictor():
    return Predictor()


@st.cache_data
def leer_json(nombre):
    return json.loads((RAIZ / "models" / nombre).read_text())


pred = cargar_predictor()
meta, ev = leer_json("metadata.json"), leer_json("evaluacion.json")
mt = meta["metricas_prueba"]

st.title("Predicción de la demanda de productos de supermercado")
st.caption("Random Forest Regressor · Corporación Favorita (Kaggle) · Proyecto de Aprendizaje Estadístico, UPAO")

tab_doc, tab_cod, tab_ejec = st.tabs(
    ["📄 Documentación del Proyecto", "💻 Código del Sistema", "▶️ Ejecución y Pruebas del Sistema"])

# --------------------------------------------------------------------------- documentación
with tab_doc:
    st.subheader("Problema")
    st.markdown(
        "Estimar las **unidades vendidas** (`unit_sales`) de un producto, en una tienda y una fecha, "
        "para apoyar la planificación de inventario. Es un problema de **regresión supervisada** "
        "sobre series de tiempo de ventas.")

    st.subheader("Datos")
    st.markdown(
        "Submuestra del dataset *Corporación Favorita Grocery Sales Forecasting* (Kaggle): "
        "**3 tiendas** (1 y 44 de Quito, 24 de Guayaquil), **80 productos** con más unidades vendidas, "
        "ventas diarias del 2016-01-01 al 2017-08-15 (**142 320 registros**). "
        f"Entrenamiento hasta 2017-05-31 ({meta['registros']['entrenamiento']:,} registros) y prueba "
        f"desde 2017-06-01 ({meta['registros']['prueba']:,}).".replace(",", " "))

    st.subheader("Modelo")
    p = meta["params"]
    st.markdown(
        f"Random Forest de **{p['n_estimators']} árboles**, profundidad máxima **{p['max_depth']}** y "
        f"mínimo **{p['min_samples_leaf']} registros por hoja**, elegidos con validación cruzada temporal. "
        "Variables: rezagos (1, 7 y 14 días), promedios móviles (7, 14 y 28 días), calendario, promoción, "
        "feriados, precio del petróleo y transacciones del día anterior. Se entrena sobre `log1p(unit_sales)`.")

    st.subheader("Resultados en el conjunto de prueba")
    c = st.columns(4)
    c[0].metric("R²", f"{mt['R2']:.4f}")
    c[1].metric("MAE", f"{mt['MAE']:.2f} u.")
    c[2].metric("RMSE", f"{mt['RMSE']:.2f} u.")
    c[3].metric("RMSLE", f"{mt['RMSLE']:.4f}")
    cv = ev["cv_resumen"]
    mej = ev["mejora_vs_mejor_base_pct"]
    st.markdown(
        f"- Validación cruzada temporal (5 folds): R² promedio **{cv['R2']['promedio']:.4f} ± "
        f"{cv['R2']['desv_estandar']:.4f}**.\n"
        f"- Frente a la mejor referencia sin aprendizaje, el modelo reduce el MAE en **{mej['MAE']} %** "
        f"y el RMSLE en **{mej['RMSLE']} %**.")
    st.dataframe(pd.DataFrame(ev["linea_base"]).T, use_container_width=True)

    for f, cap in [("fig06-importancia-real-vs-predicho.png", "Importancia de variables y real vs predicho"),
                   ("fig08-validacion-cruzada.png", "Validación cruzada temporal"),
                   ("fig10-error-segmentos.png", "Error por segmento")]:
        if (IMG / f).exists():
            st.image(str(IMG / f), caption=cap)

    st.subheader("Limitaciones")
    st.markdown(
        "- El modelo se entrenó con una submuestra (3 tiendas, 80 productos); no representa todo el dataset.\n"
        "- El RMSLE no alcanza la referencia de 0.40 planteada, y el desempeño varía entre periodos.\n"
        "- Necesita las ventas de los días anteriores, por eso solo predice fechas del histórico y el día "
        "siguiente. Tiene fines académicos: no debe usarse para decisiones reales de inventario.")
    st.markdown(f"Repositorio e informe completo: [{REPO}]({REPO})")

# --------------------------------------------------------------------------- código
with tab_cod:
    st.markdown(f"Todo el código está en el [repositorio de GitHub]({REPO}). Estructura:")
    st.code("""data/muestra_favorita.csv.gz   submuestra de Kaggle
src/features.py                limpieza y variables (rezagos sin fuga de información)
src/train.py                   entrenamiento y exportación del modelo
src/tuning.py                  selección de hiperparámetros (validación cruzada temporal)
src/predict.py                 predicción usada por esta aplicación
src/evaluate.py                métricas MAE, RMSE, RMSLE y R²
src/reporte.py                 evaluación completa y figuras del informe
models/                        modelo exportado y métricas
app/streamlit_app.py           esta aplicación
tests/                         pruebas automáticas T1 a T6
notebooks/                     cuaderno de Google Colab
docs/                          informe del proyecto""", language="text")
    archivo = st.selectbox("Ver archivo", ["src/features.py", "src/train.py", "src/predict.py",
                                           "src/tuning.py", "src/evaluate.py", "tests/test_sistema.py"])
    st.code((RAIZ / archivo).read_text(), language="python", line_numbers=True)

# --------------------------------------------------------------------------- ejecución
with tab_ejec:
    st.subheader("Predicción")
    tiendas, productos = pred.tiendas(), pred.productos()
    etiqueta_t = {r.store_nbr: f"Tienda {r.store_nbr} — {r.city} (tipo {r.type})" for r in tiendas.itertuples()}
    etiqueta_p = {r.item_nbr: f"{r.item_nbr} — {r.family}" for r in productos.itertuples()}

    c1, c2 = st.columns(2)
    store = c1.selectbox("Tienda", list(etiqueta_t), format_func=etiqueta_t.get)
    familia = c2.selectbox("Familia de producto", ["Todas"] + sorted(productos["family"].unique()))
    lista = productos if familia == "Todas" else productos[productos["family"] == familia]
    items = lista["item_nbr"].tolist()
    defecto = 1503844 if 1503844 in items else items[0]   # producto de mayor venta de la muestra
    item = st.selectbox("Producto", items, index=items.index(defecto), format_func=etiqueta_p.get)

    modo = st.radio("Tipo de consulta", [f"Pronóstico del día siguiente ({pred.fecha_pronostico.date()})",
                                         "Fecha del histórico (compara con la venta real)"], horizontal=True)
    try:
        if modo.startswith("Pronóstico"):
            c1, c2 = st.columns(2)
            promo = c1.toggle("El producto estará en promoción")
            feriado = c2.toggle("Es feriado")
            r = pred.pronosticar(store, item, onpromotion=promo, is_holiday=feriado)
            st.metric(f"Unidades estimadas para el {r['fecha'].date()}", f"{r['prediccion']:.1f}")
            hasta = pred.fecha_max
        else:
            fecha = st.date_input("Fecha", value=pd.Timestamp("2017-07-15"),
                                  min_value=pred.fecha_min, max_value=pred.fecha_max)
            r = pred.evaluar(store, item, fecha)
            c = st.columns(3)
            c[0].metric("Predicción", f"{r['prediccion']:.1f} u.")
            c[1].metric("Venta real", f"{r['real']:.1f} u.")
            c[2].metric("Error absoluto", f"{abs(r['prediccion'] - r['real']):.1f} u.")
            if r["onpromotion"]:
                st.caption("Ese día el producto estaba en promoción.")
            hasta = fecha

        h = pred.historial(store, item, hasta=hasta, dias=60).set_index("date")
        st.markdown("**Últimos 60 días: venta real y predicción del modelo**")
        st.line_chart(h.rename(columns={"real": "Venta real", "prediccion": "Predicción"}))
    except EntradaInvalida as e:
        st.warning(str(e))

    st.divider()
    st.subheader("Pruebas del sistema")
    st.table(pd.DataFrame([
        ["T1", "Rezagos sin fuga de información", "lag_1 es la venta del día anterior; ma_7 no incluye el día actual"],
        ["T2", "Separación cronológica", "Fecha máxima de entrenamiento < fecha mínima de prueba"],
        ["T3", "Métricas", "RMSLE y R² coinciden con valores calculados a mano"],
        ["T4", "Predicción válida", "Un único número no negativo por consulta"],
        ["T5", "Entradas inválidas", "Mensaje claro, sin que la aplicación falle"],
        ["T6", "Regresión del modelo", f"Reproduce MAE ≈ {mt['MAE']:.2f} y R² ≈ {mt['R2']:.4f}"],
    ], columns=["ID", "Prueba", "Resultado esperado"]).set_index("ID"))
    if st.button("Ejecutar las pruebas ahora"):
        with st.spinner("Ejecutando pytest…"):
            out = subprocess.run([sys.executable, "-m", "pytest", "-v", "--no-header", "-p", "no:cacheprovider"],
                                 cwd=RAIZ, capture_output=True, text=True)
        (st.success if out.returncode == 0 else st.error)(
            "Todas las pruebas pasaron." if out.returncode == 0 else "Alguna prueba falló.")
        st.code(out.stdout[-4000:], language="text")
    st.caption(f"Las mismas pruebas se ejecutan en GitHub Actions con cada cambio: {REPO}/actions")
