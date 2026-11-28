"""Aplicación web del sistema de predicción de demanda (Corporación Favorita).

Ejecutar:  streamlit run app/streamlit_app.py
"""
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.predict import EntradaInvalida, Predictor  # noqa: E402

REPO = "https://github.com/J05U307/prediccion-demanda-favorita"
IMG = RAIZ / "docs" / "img"

FAMILIAS = {
    "BEVERAGES": "Bebidas", "BREAD/BAKERY": "Panadería", "DAIRY": "Lácteos", "EGGS": "Huevos",
    "FROZEN FOODS": "Congelados", "GROCERY I": "Abarrotes", "MEATS": "Carnes",
    "PERSONAL CARE": "Cuidado personal", "POULTRY": "Pollo y aves", "PRODUCE": "Frutas y verduras",
}
A_GRANEL = {"MEATS", "POULTRY", "PRODUCE"}          # se venden por peso: las ventas están en kg
TIENDAS = {1: "Quito (1)", 24: "Guayaquil (24)", 44: "Quito (44)"}
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
AZUL, NARANJA, GRIS = "#2f6fae", "#e08a1e", "#9fb6cd"

st.set_page_config(page_title="Predicción de demanda · Supermercado", page_icon=":material/storefront:",
                   layout="centered")
st.html("""<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem;}
  .resultado {border-radius: 14px; padding: 1.1rem 1.3rem; margin: .4rem 0 1rem;
              background: rgba(47,111,174,.08); border: 1px solid rgba(47,111,174,.25);}
  .resultado .cifra {font-size: 2.6rem; font-weight: 700; line-height: 1.1;}
  .resultado .unidad {font-size: 1.1rem; font-weight: 500; opacity: .75;}
  .resultado .rango {font-size: .95rem; opacity: .8; margin-top: .2rem;}
  .resultado .frase {font-size: 1.02rem; margin-top: .7rem; line-height: 1.45;}
  .semaforo {display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-weight: 600;
             font-size: .85rem; margin-top: .6rem;}
  .verde {background: #d9f2e3; color: #1d6b3c;} .ambar {background: #fbecc9; color: #7a5200;}
  .rojo {background: #f8d9d6; color: #8f2a20;}
  .paso {height: 100%;}
  h1 {font-size: 2rem !important; padding-bottom: .2rem !important;}
  @media (max-width: 640px) { .resultado .cifra {font-size: 2.1rem;} h1 {font-size: 1.55rem !important;}
    .block-container {padding-top: 1.2rem;} }
</style>""")


# ----------------------------------------------------------------------------- utilidades
@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_predictor():
    return Predictor()


@st.cache_data
def leer_json(nombre):
    return json.loads((RAIZ / "models" / nombre).read_text())


def fecha_larga(f):
    f = pd.Timestamp(f)
    return f"{DIAS[f.day_of_week]} {f.day} de {MESES[f.month - 1]} de {f.year}"


def cantidad(x, kg):
    return f"{x:,.1f}".replace(",", " ") if kg else f"{x:,.0f}".replace(",", " ")


@st.cache_data
def catalogo():
    p = cargar_predictor()
    ventas = p.hist.groupby("item_nbr")["unit_sales"].sum()
    prod = p.productos().assign(ventas=lambda d: d["item_nbr"].map(ventas))
    prod["puesto"] = prod.groupby("family")["ventas"].rank(ascending=False, method="first").astype(int)
    prod["n_familia"] = prod.groupby("family")["item_nbr"].transform("size")
    return prod.sort_values(["family", "puesto"])


def grafico(h, destacado, rango=None, kg=False):
    """Barras = venta real; línea = predicción; el día consultado resaltado."""
    unidad = "kg" if kg else "unidades"
    h = h.copy()
    h["Día"] = pd.to_datetime(h["date"])
    h["Tipo"] = ["Día consultado" if d == destacado else "Días anteriores" for d in h["Día"]]
    eje_x = alt.X("yearmonthdate(Día):O", title=None,
                  axis=alt.Axis(format="%d/%m", labelAngle=0, labelOverlap=True, ticks=False))
    base = alt.Chart(h).encode(x=eje_x)
    barras = base.mark_bar(opacity=.9, width=alt.RelativeBandSize(.75), cornerRadiusTopLeft=3,
                           cornerRadiusTopRight=3).encode(
        y=alt.Y("real:Q", title=unidad),
        color=alt.Color("Tipo:N", scale=alt.Scale(domain=["Días anteriores", "Día consultado"],
                                                  range=[GRIS, AZUL]), legend=None),
        tooltip=[alt.Tooltip("Día:T", format="%d/%m/%Y"), alt.Tooltip("real:Q", title="Venta real", format=".1f"),
                 alt.Tooltip("prediccion:Q", title="Predicción", format=".1f")])
    linea = base.mark_line(color=NARANJA, strokeWidth=2.5,
                           point=alt.OverlayMarkDef(color=NARANJA, size=22)).encode(y="prediccion:Q")
    capas = [barras, linea]
    if rango is not None:   # pronóstico: rombo con su rango probable
        f = pd.DataFrame({"Día": [destacado], "pred": [rango[0]], "lo": [rango[1]], "hi": [rango[2]]})
        capas += [alt.Chart(f).mark_rule(color=NARANJA, strokeWidth=4, opacity=.55).encode(
                      x=eje_x, y="lo:Q", y2="hi:Q"),
                  alt.Chart(f).mark_point(color=NARANJA, filled=True, size=220, shape="diamond", opacity=1).encode(
                      x=eje_x, y="pred:Q",
                      tooltip=[alt.Tooltip("pred:Q", title="Predicción", format=".1f"),
                               alt.Tooltip("lo:Q", title="Mínimo probable", format=".1f"),
                               alt.Tooltip("hi:Q", title="Máximo probable", format=".1f")])]
    return alt.layer(*capas).properties(height=280)


def leyenda(pronostico):
    extra = ("El rombo naranja es la predicción para el día siguiente y la raya vertical, su rango probable."
             if pronostico else "La barra azul es el día que elegiste.")
    st.caption(f":material/info: **Cómo leer el gráfico:** cada barra es lo que realmente se vendió ese día. "
               f"La línea naranja es lo que el sistema habría predicho. Si la línea sigue de cerca la altura de "
               f"las barras, el sistema está acertando. {extra}")


pred = cargar_predictor()
meta, ev = leer_json("metadata.json"), leer_json("evaluacion.json")
mt, res = meta["metricas_prueba"], ev["residuos"]

st.title("Predicción de demanda en supermercados")
st.caption("Estima cuánto se venderá de un producto en una tienda, a partir de sus ventas anteriores.")

tab_pred, tab_doc, tab_cod = st.tabs([":material/query_stats: Predecir", ":material/menu_book: Documentación",
                                      ":material/code: Código"])

# ============================================================================= PREDECIR
with tab_pred:
    cat = catalogo()

    store = st.segmented_control("Tienda (ciudad y número)", list(TIENDAS), format_func=TIENDAS.get, default=44,
                                 selection_mode="single", key="tienda")
    store = store or 44

    c1, c2 = st.columns(2)
    familias = sorted(cat["family"].unique(), key=lambda f: FAMILIAS[f])
    familia = c1.selectbox("Tipo de producto", familias, index=familias.index("PRODUCE"),
                           format_func=lambda f: f"{FAMILIAS[f]} ({f})")
    lista = cat[cat["family"] == familia]
    etiqueta = {r.item_nbr: f"N.º {r.puesto} en ventas · cód. {r.item_nbr}" for r in lista.itertuples()}
    item = c2.selectbox("Producto", lista["item_nbr"].tolist(), format_func=etiqueta.get,
                        help="Kaggle publicó los productos solo con un código, sin su nombre comercial. "
                             "Se ordenan del más vendido al menos vendido dentro de su tipo.")
    kg = familia in A_GRANEL
    unidad = "kg" if kg else "unidades"

    modo = st.segmented_control(
        "¿Qué quieres hacer?", ["predecir", "comprobar"], default="predecir", key="modo",
        format_func={"predecir": ":material/trending_up: Predecir el día siguiente",
                     "comprobar": ":material/fact_check: Comprobar con un día pasado"}.get)
    modo = modo or "predecir"

    try:
        if modo == "predecir":
            st.info(f"Los datos de ventas llegan hasta el **{fecha_larga(pred.fecha_max)}**. El sistema predice "
                    f"el día siguiente, **{fecha_larga(pred.fecha_pronostico)}**, usando las ventas de los días "
                    "previos. Por eso no puede predecir cualquier fecha futura.", icon=":material/event:")
            c1, c2 = st.columns(2)
            promo = c1.segmented_control("¿El producto estará en promoción?", ["No", "Sí"], default="No",
                                         key="promo") == "Sí"
            feriado = c2.segmented_control("¿Ese día es feriado?", ["No", "Sí"], default="No",
                                           key="feriado") == "Sí"
            r = pred.pronosticar(store, item, onpromotion=promo, is_holiday=feriado)
            p, (lo, hi), prom = r["prediccion"], r["rango"], r["promedio_7d"]
            if prom > 0:
                var = (p - prom) / prom * 100
                comp = (f"{'más' if var >= 0 else 'menos'} que su promedio de la última semana "
                        f"({cantidad(prom, kg)} {unidad} al día)")
                comp = f"un {abs(var):.0f} % {comp}" if abs(var) >= 3 else f"casi lo mismo que su promedio de la última semana ({cantidad(prom, kg)} {unidad} al día)"
            else:
                comp = "aunque en la última semana no tuvo ventas"
            st.html(f"""<div class="resultado">
                <div class="cifra">≈ {cantidad(p, kg)} <span class="unidad">{unidad}</span></div>
                <div class="rango">Lo más probable: entre {cantidad(lo, kg)} y {cantidad(hi, kg)} {unidad}</div>
                <div class="frase">Se estima que la tienda <b>{TIENDAS[store]}</b> venderá unos <b>{cantidad(p, kg)}
                {unidad}</b> de este producto el {fecha_larga(r['fecha'])}: {comp}.
                {"Con la promoción activada. " if promo else ""}{"Considerando que es feriado." if feriado else ""}
                </div></div>""")
            efectos = {}   # cambio porcentual al activar cada opción, con la otra como está
            for nombre, con, sin in (
                    ("la promoción", dict(onpromotion=1, is_holiday=feriado), dict(onpromotion=0, is_holiday=feriado)),
                    ("el feriado", dict(onpromotion=promo, is_holiday=1), dict(onpromotion=promo, is_holiday=0))):
                a, b = (pred.pronosticar(store, item, **k)["prediccion"] for k in (con, sin))
                efectos[nombre] = (a - b) / b * 100 if b > 0 else 0
            nulos = [n for n, v in efectos.items() if abs(v) < 1]
            partes = [f"{n} la cambia en {v:+.0f} %" for n, v in efectos.items() if abs(v) >= 1]
            if len(nulos) == 2:
                partes = ["ni la promoción ni el feriado cambian la estimación"]
            elif nulos:
                partes.append(f"{nulos[0]} no la cambia")
            st.caption(f":material/tune: En este producto, {' y '.join(partes)}. El sistema se guía sobre todo "
                       "por las ventas de los días anteriores; la promoción y los feriados pesan poco en sus "
                       "decisiones.")
            h = pred.historial(store, item, dias=30)
            h = pd.concat([h, pd.DataFrame({"date": [r["fecha"]], "real": [None], "prediccion": [None]})])
            st.altair_chart(grafico(h, r["fecha"], rango=(p, lo, hi), kg=kg), use_container_width=True)
            leyenda(pronostico=True)
        else:
            st.info(f"Elige un día entre el **{pred.inicio_prueba.strftime('%d/%m/%Y')}** y el "
                    f"**{pred.fecha_max.strftime('%d/%m/%Y')}**. El sistema nunca vio esos días mientras "
                    "aprendía, así que la comparación con la venta real es justa.", icon=":material/verified:")
            fecha = st.date_input("Día a comprobar", value=pred.fecha_max, min_value=pred.inicio_prueba,
                                  max_value=pred.fecha_max, format="DD/MM/YYYY")
            r = pred.evaluar(store, item, fecha)
            p, real, prom = r["prediccion"], r["real"], r["promedio_7d"]
            err = abs(p - real)
            rel = err / max(prom, real, 1)
            clase, texto = (("verde", "Muy cercano") if rel <= .2 else ("ambar", "Aproximado") if rel <= .5
                            else ("rojo", "Lejano"))
            detalles = []
            if r["onpromotion"]:
                detalles.append("ese día el producto estaba en promoción")
            if r["is_holiday"]:
                detalles.append("era feriado")
            st.html(f"""<div class="resultado">
                <div class="cifra">{cantidad(p, kg)} <span class="unidad">{unidad} {"predichos" if kg else "predichas"}</span></div>
                <div class="rango">Venta real: <b>{cantidad(real, kg)} {unidad}</b> · diferencia de
                {cantidad(err, kg)} {unidad}</div>
                <span class="semaforo {clase}">{texto}</span>
                <div class="frase">El {fecha_larga(r['fecha'])}, la tienda {TIENDAS[store]} vendió
                <b>{cantidad(real, kg)} {unidad}</b> y el sistema había estimado <b>{cantidad(p, kg)}</b>
                {"(" + " y ".join(detalles) + ")" if detalles else ""}.
                La diferencia equivale al {rel * 100:.0f} % de su venta habitual.</div></div>""")
            st.caption(":material/info: **Muy cercano**: la diferencia es hasta el 20 % de la venta habitual del "
                       "producto. **Aproximado**: entre 20 % y 50 %. **Lejano**: más del 50 %.")
            st.altair_chart(grafico(pred.historial(store, item, hasta=fecha, dias=30), pd.Timestamp(fecha), kg=kg),
                            use_container_width=True)
            leyenda(pronostico=False)
        if kg:
            st.caption(":material/scale: Este tipo de producto se vende a granel, por eso las cantidades están "
                       "en kilogramos.")
    except EntradaInvalida as e:
        st.warning(str(e), icon=":material/warning:")

# ============================================================================= DOCUMENTACIÓN
with tab_doc:
    st.subheader("¿Qué hace este sistema?", divider="gray")
    st.markdown(
        "Un supermercado necesita saber **cuánto va a vender** de cada producto para no quedarse sin "
        "existencias ni comprar de más. Este sistema aprende de las ventas pasadas y **estima la venta del día "
        "siguiente** de un producto en una tienda.")

    st.subheader("¿De dónde salen los datos?", divider="gray")
    st.markdown(
        "De **Corporación Favorita**, una cadena de supermercados de Ecuador, que publicó sus ventas reales en "
        "Kaggle. Usamos una parte manejable:\n"
        "- **3 tiendas**: dos en Quito y una en Guayaquil.\n"
        "- **80 productos**, los más vendidos.\n"
        "- **Ventas diarias** de enero de 2016 a agosto de 2017: **142 320 registros**.\n\n"
        "Además de las ventas, el sistema considera si hubo promoción, si fue feriado, el día de la semana y el "
        "precio del petróleo (importante en la economía de Ecuador).")

    st.subheader("¿Cómo funciona?", divider="gray")
    pasos = [(":material/database:", "1. Datos", "Ventas diarias de cada producto en cada tienda."),
             (":material/cleaning_services:", "2. Limpieza", "Las devoluciones (ventas negativas) se cuentan como 0."),
             (":material/history:", "3. Memoria", "Para cada día se calcula cuánto se vendió ayer, hace una "
                                                    "semana y el promedio de las últimas semanas."),
             (":material/forest:", "4. Modelo", "Un «bosque aleatorio»: 100 árboles de decisión que opinan "
                                                 "por separado y se promedian sus respuestas."),
             (":material/insights:", "5. Predicción", "El resultado es la venta estimada y un rango probable.")]
    for fila in (pasos[:3], pasos[3:]):
        cols = st.columns(3)
        for col, (icono, titulo, texto) in zip(cols, fila):
            with col.container(border=True):
                st.markdown(f"**{icono} {titulo}**")
                st.caption(texto)

    st.subheader("¿Qué tan bien funciona?", divider="gray")
    st.markdown("Se probó con los días de junio a agosto de 2017, que el sistema **nunca vio** mientras aprendía:")
    c = st.columns(3)
    c[0].metric("Explica la variación de las ventas", f"{mt['R2'] * 100:.0f} %",
                help="Coeficiente R². 100 % sería acertar exactamente todos los días.")
    c[1].metric("Casos con error ≤ 10", f"{res['pct_error_hasta_10']:.0f} %",
                help="Porcentaje de predicciones que se alejan 10 unidades (o kg) o menos de la venta real.")
    c[2].metric("Mejor que una regla simple", f"{ev['mejora_vs_mejor_base_pct']['MAE']:.0f} %",
                help="Reducción del error frente a la mejor regla sin aprendizaje, como «repetir lo que se "
                     "vendió hace una semana».")
    st.markdown(
        f"En la mitad de los casos el error es de **{res['mediana_error_abs']:.1f} unidades o menos**. "
        "Acierta mejor en productos de venta estable y se equivoca más en días con promociones o feriados "
        "poco frecuentes, y en productos de mucha venta.")

    st.subheader("Límites", divider="gray")
    st.markdown(
        "- Aprendió solo de 3 tiendas y 80 productos: no sirve para otras tiendas ni productos.\n"
        "- Solo predice el día siguiente al último dato, porque necesita las ventas de los días anteriores.\n"
        "- Es un proyecto académico: no debe usarse para decisiones reales de inventario.")

    with st.expander("Detalles técnicos", icon=":material/science:"):
        p = meta["params"]
        st.markdown(
            f"**Modelo:** Random Forest Regressor (scikit-learn) con {p['n_estimators']} árboles, profundidad "
            f"máxima {p['max_depth']} y mínimo {p['min_samples_leaf']} registros por hoja, elegidos con "
            "validación cruzada temporal de 5 bloques. Se entrena sobre `log1p(unit_sales)`.\n\n"
            "**Separación:** entrenamiento del 01/01/2016 al 31/05/2017 y prueba del 01/06/2017 al 15/08/2017.")
        st.markdown("**Métricas en el conjunto de prueba** frente a reglas sin aprendizaje:")
        st.dataframe(pd.DataFrame(ev["linea_base"]).T.round(4), use_container_width=True)
        cv = ev["cv_resumen"]["R2"]
        st.markdown(f"**Validación cruzada:** R² promedio {cv['promedio']:.4f} ± {cv['desv_estandar']:.4f}.")
        for f, cap in [("fig06-importancia-real-vs-predicho.png", "Importancia de variables y real vs predicho"),
                       ("fig08-validacion-cruzada.png", "Validación cruzada temporal"),
                       ("fig10-error-segmentos.png", "Error por segmento")]:
            if (IMG / f).exists():
                st.image(str(IMG / f), caption=cap)

    with st.expander("¿Cómo sabemos que el sistema funciona?", icon=":material/verified:"):
        st.markdown("Seis pruebas automáticas revisan el sistema cada vez que se cambia el código:")
        pruebas = [
            ("T1", "No hace trampa", "Para predecir un día solo usa ventas de días anteriores, nunca del mismo día."),
            ("T2", "Orden en el tiempo", "Aprende con fechas anteriores a las que se usan para evaluarlo."),
            ("T3", "Cálculos correctos", "Las métricas coinciden con resultados calculados a mano."),
            ("T4", "Respuestas válidas", "Cada consulta devuelve un solo número, nunca negativo."),
            ("T5", "Datos fuera de rango", "Una tienda, producto o fecha inexistente da un mensaje claro."),
            ("T6", "Modelo estable", f"El modelo publicado reproduce sus métricas (error medio ≈ {mt['MAE']:.2f})."),
        ]
        st.dataframe(pd.DataFrame(pruebas, columns=["ID", "Prueba", "Qué comprueba"]), hide_index=True,
                     use_container_width=True)
        if st.button("Ejecutar las pruebas ahora", icon=":material/play_arrow:"):
            with st.spinner("Ejecutando pruebas…"):
                out = subprocess.run([sys.executable, "-m", "pytest", "-v", "--no-header", "-p",
                                      "no:cacheprovider"], cwd=RAIZ, capture_output=True, text=True)
            if out.returncode == 0:
                st.success("Todas las pruebas pasaron.", icon=":material/check_circle:")
            else:
                st.error("Alguna prueba falló.", icon=":material/error:")
            with st.expander("Ver salida de pytest"):
                st.code(out.stdout[-4000:], language="text")

# ============================================================================= CÓDIGO
with tab_cod:
    st.subheader("Código fuente", divider="gray")
    st.markdown("Todo el proyecto es abierto: el código, los datos, el modelo entrenado y el informe están "
                "publicados en GitHub.")
    st.link_button("Abrir el repositorio en GitHub", REPO, icon=":material/open_in_new:", type="primary",
                   use_container_width=True)

    st.subheader("Qué hay en el repositorio")
    partes = [
        (":material/database:", "Datos", "Muestra de ventas usada por el sistema.", "tree/main/data"),
        (":material/functions:", "Lógica del sistema", "Limpieza, variables, entrenamiento, evaluación y "
                                                        "predicción.", "tree/main/src"),
        (":material/model_training:", "Modelo entrenado", "Archivo del modelo y sus métricas.", "tree/main/models"),
        (":material/web:", "Esta aplicación", "Interfaz web hecha con Streamlit.", "tree/main/app"),
        (":material/task_alt:", "Pruebas automáticas", "Pruebas T1 a T6 y su ejecución en GitHub Actions.",
         "actions"),
        (":material/description:", "Informe", "Documento completo del proyecto.", "blob/main/docs/informe.md"),
    ]
    for fila in (partes[:3], partes[3:]):
        cols = st.columns(3)
        for col, (icono, titulo, texto, ruta) in zip(cols, fila):
            with col.container(border=True):
                st.markdown(f"**{icono} {titulo}**")
                st.caption(texto)
                st.link_button("Ver", f"{REPO}/{ruta}", icon=":material/arrow_outward:", use_container_width=True)

    st.subheader("Ejecutarlo en tu computadora")
    st.code(f"git clone {REPO}.git\ncd prediccion-demanda-favorita\npip install -r requirements.txt\n"
            "streamlit run app/streamlit_app.py", language="bash")
