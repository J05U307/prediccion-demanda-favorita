"""Diagramas del capítulo VII del informe (Figuras 12 y 13).

Uso:  python scripts/diagramas.py   -> docs/img/fig12-flujo-despliegue.png, fig13-arquitectura-app.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

IMG = Path(__file__).resolve().parent.parent / "docs" / "img"
BORDE, RELLENO, OSCURO, TEXTO, GRIS = "#8fa9dc", "#f1f4fb", "#2c4f8f", "#1f2a44", "#6b6b6b"


def caja(ax, x, y, w, h, titulo, lineas=(), relleno=RELLENO, borde=BORDE, lw=2.5, tam=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=relleno, ec=borde, lw=lw))
    ax.text(x + w / 2, y + h - .32, titulo, ha="center", va="top", fontsize=tam, weight="bold", color=TEXTO)
    for i, l in enumerate(lineas):
        ax.text(x + w / 2, y + h - .82 - i * .36, l, ha="center", va="top", fontsize=10.5, color=TEXTO)


def flecha(ax, x0, y0, x1, y1, etiqueta=None, color=OSCURO):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=2.4, color=color))
    if etiqueta:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + .18, etiqueta, ha="center", fontsize=9, style="italic", color=GRIS)


def lienzo(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def figura12():
    fig, ax = lienzo(16, 4.6)
    pasos = [("Datos", ["muestra_favorita.csv.gz", "3 tiendas · 80 productos", "2015-11 a 2017-08"]),
             ("Entrenamiento", ["src/tuning.py · train.py", "reporte.py (local", "o Google Colab)"]),
             ("GitHub", ["código, datos, modelo", "rf_favorita.joblib", "Actions: pruebas T1–T6"]),
             ("Streamlit Cloud", ["instala requirements.txt", "y ejecuta", "app/streamlit_app.py"]),
             ("Usuario", ["navegador o celular", "URL pública"])]
    w, h, sep = 2.55, 2.6, .7
    for i, (t, ls) in enumerate(pasos):
        x = .35 + i * (w + sep)
        caja(ax, x, .95, w, h, t, ls, relleno="#dfe6f5" if t == "Usuario" else RELLENO)
        if i:
            flecha(ax, x - sep + .08, 2.25, x - .08, 2.25, ["", "lee", "git push", "despliega", "HTTPS"][i])
    ax.text(.35, .45, "Desarrollo y entrenamiento (fuera de línea)", fontsize=11, style="italic", color=GRIS)
    ax.text(15.65, .45, "Producción (en línea)", fontsize=11, style="italic", color=GRIS, ha="right")
    ax.text(8, 4.2, "Cada git push vuelve a ejecutar las pruebas y actualiza la aplicación publicada",
            ha="center", fontsize=10.5, color=OSCURO)
    fig.savefig(IMG / "fig12-flujo-despliegue.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figura13():
    fig, ax = lienzo(16, 8)
    caja(ax, .3, 3.3, 2.3, 1.8, "Usuario", ["navegador web", "o celular"], relleno="#dfe6f5")
    ax.add_patch(FancyBboxPatch((3.3, .5), 9.4, 7.1, boxstyle="round,pad=0,rounding_size=.15", fc="white",
                                ec=OSCURO, lw=3))
    ax.text(8, 7.25, "Aplicación web en Streamlit (app/streamlit_app.py)", ha="center", fontsize=15,
            weight="bold", color=OSCURO)
    for i, (t, ls) in enumerate([("Predecir", ["formulario, resultado", "y gráfico"]),
                                 ("Documentación", ["explicación sencilla,", "métricas y pruebas"]),
                                 ("Código", ["enlaces al", "repositorio"])]):
        caja(ax, 3.7 + i * 3.0, 5.0, 2.75, 1.75, t, ls, tam=13)
    ax.text(3.7, 4.65, "Pestañas de la web", fontsize=10.5, style="italic", color=GRIS)
    ax.text(3.7, 4.2, "Flujo de una consulta en la pestaña Predecir:", fontsize=10.5, style="italic", color=GRIS)
    flujo = [("Formulario", ["tienda, producto,", "modo, promoción", "y feriado"]),
             ("predict.py", ["rezagos y medias", "móviles con", "features.py"]),
             ("Random Forest", ["rf_favorita.joblib", "(modelo +", "codificador)"]),
             ("Resultado", ["cifra, rango", "probable, frase", "y gráfico"])]
    for i, (t, ls) in enumerate(flujo):
        x = 3.7 + i * 2.25
        caja(ax, x, .85, 2.0, 3.0, t, ls, tam=12)
        if i:
            flecha(ax, x - .23, 2.35, x - .03, 2.35)
    flecha(ax, 2.65, 4.45, 3.25, 4.45, "HTTPS")
    flecha(ax, 3.25, 3.95, 2.65, 3.95, color=GRIS)
    caja(ax, 13.3, 2.6, 2.4, 3.0, "Repositorio", ["models/", "data/", "src/", "docs/img/"], relleno="#f4f4f4",
         borde="#8a8a8a")
    flecha(ax, 13.25, 4.1, 12.75, 4.1, color=GRIS)
    ax.text(14.5, 2.2, "se cargan una sola vez\nal iniciar la app\n(st.cache_resource)", ha="center", va="top",
            fontsize=10, style="italic", color=GRIS)
    fig.savefig(IMG / "fig13-arquitectura-app.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figura12()
    figura13()
    print("Figuras 12 y 13 generadas en", IMG)
