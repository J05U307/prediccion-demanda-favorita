"""Evaluación completa del modelo final (Parte VI del informe).

Genera las tablas en models/evaluacion.json y las figuras en docs/img/:
  fig05  búsqueda de hiperparámetros (a partir de models/tuning.csv)
  fig06  importancia de variables y real vs predicho
  fig07  métricas en entrenamiento y prueba (sobreajuste)
  fig08  validación cruzada temporal
  fig09  comparación con modelos de referencia
  fig10  error por segmento
  fig11  análisis de residuos

Uso:  python -m src.reporte
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import metricas
from src.features import FEATURES, RAIZ, TARGET, cargar_muestra, construir_dataset, separar
from src.train import PARAMS_FINAL, ajustar_encoder, entrenar, matriz, predecir
from src.tuning import folds_temporales

IMG = RAIZ / "docs" / "img"
SALIDA = RAIZ / "models" / "evaluacion.json"
AZUL, GRIS, ROJO, NARANJA = "#2f6fae", "#c4c4c4", "#c0392b", "#e08a1e"
DIAS = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(IMG / nombre, dpi=130)
    plt.close(fig)
    print("  figura:", nombre)


def tabla(df):
    return json.loads(df.round(4).to_json(orient="index", force_ascii=False))


def figura_tuning():
    """fig05: RMSLE de validación y tamaño de cada configuración de la búsqueda."""
    d = pd.read_csv(RAIZ / "models" / "tuning.csv").sort_values("cv_RMSLE", ascending=False)
    prof = d["max_depth"].map(lambda v: "sin límite" if pd.isna(v) else f"{int(v)}")
    d["etq"] = "prof. " + prof + " · hoja " + d["min_samples_leaf"].astype(int).astype(str)
    final = (d["max_depth"] == PARAMS_FINAL["max_depth"]) & (d["min_samples_leaf"] == PARAMS_FINAL["min_samples_leaf"])
    orig = d["max_depth"].isna() & (d["min_samples_leaf"] == 1)
    colores = np.where(final, AZUL, np.where(orig, ROJO, GRIS))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    ax[0].barh(d["etq"], d["cv_RMSLE"], color=colores)
    ax[0].set_xlim(d["cv_RMSLE"].min() - .005, d["cv_RMSLE"].max() + .002)
    ax[0].set(title="RMSLE promedio en validación cruzada (menor es mejor)")
    ax[1].barh(d["etq"], d["memoria_mb"], color=colores)
    for y, v in enumerate(d["memoria_mb"]):
        ax[1].text(v, y, f" {v:.0f} MB", va="center", fontsize=8)
    ax[1].set(title="Tamaño del modelo en memoria (MB, escala log)", xscale="log")
    fig.suptitle("Búsqueda de hiperparámetros (azul: modelo final; rojo: modelo original)")
    guardar(fig, "fig05-busqueda-hiperparametros.png")


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    figura_tuning()

    train, test = separar(construir_dataset(cargar_muestra()))
    enc = ajustar_encoder(train)
    X_train, X_test = matriz(train, enc), matriz(test, enc)
    y_train, y_test = train[TARGET].values, test[TARGET].values
    model = entrenar(X_train, np.log1p(y_train), PARAMS_FINAL)
    pred, pred_train = predecir(model, X_test), predecir(model, X_train)
    m_train, m_test = metricas(y_train, pred_train), metricas(y_test, pred)
    out = {"params": PARAMS_FINAL}

    # --- importancia y real vs predicho (fig05) ---
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    out["importancia"] = imp.round(4).to_dict()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    imp.head(12).iloc[::-1].plot(kind="barh", ax=ax[0], color=AZUL)
    ax[0].set_title("Importancia de variables (top 12)")
    ax[1].scatter(y_test, pred, s=6, alpha=0.3, color=AZUL)
    lim = max(y_test.max(), pred.max())
    ax[1].plot([0, lim], [0, lim], "--", color=ROJO, lw=1)
    ax[1].set(xlabel="unit_sales real", ylabel="unit_sales predicho", title="Real vs predicho (prueba)")
    guardar(fig, "fig06-importancia-real-vs-predicho.png")

    # --- entrenamiento vs prueba (fig07) ---
    sobre = pd.DataFrame({"Entrenamiento": m_train, "Prueba": m_test}).T
    out["entrenamiento_vs_prueba"] = tabla(sobre)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.5))
    for a, k in zip(ax, sobre.columns):
        a.bar(sobre.index, sobre[k], color=[GRIS, AZUL])
        a.set_title(k)
        for i, v in enumerate(sobre[k]):
            a.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    guardar(fig, "fig07-entrenamiento-vs-prueba.png")

    # --- validación cruzada temporal (fig08) ---
    y_log = np.log1p(y_train)
    filas = []
    for k, (m_tr, m_va) in enumerate(folds_temporales(train), start=1):
        rf = entrenar(X_train[m_tr], y_log[m_tr], PARAMS_FINAL)
        r = metricas(y_train[m_va], predecir(rf, X_train[m_va]))
        d = train.loc[m_va, "date"]
        r.update(Fold=k, periodo=f"{d.min().date()} a {d.max().date()}",
                 registros_entrenamiento=int(m_tr.sum()), registros_validacion=int(m_va.sum()))
        filas.append(r)
    cv = pd.DataFrame(filas).set_index("Fold")
    cols = ["MAE", "RMSE", "RMSLE", "R2"]
    out["cv_folds"] = tabla(cv)
    out["cv_resumen"] = tabla(pd.DataFrame({"promedio": cv[cols].mean(), "desv_estandar": cv[cols].std()}))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cv["R2"].plot(kind="bar", ax=ax[0], color=AZUL, rot=0)
    ax[0].axhline(m_test["R2"], color=ROJO, ls="--", lw=1, label=f"Prueba = {m_test['R2']:.3f}")
    ax[0].set(title="R² por fold", ylim=(0, 1)); ax[0].legend()
    cv["RMSLE"].plot(kind="bar", ax=ax[1], color=NARANJA, rot=0)
    ax[1].axhline(m_test["RMSLE"], color=ROJO, ls="--", lw=1, label=f"Prueba = {m_test['RMSLE']:.3f}")
    ax[1].set_title("RMSLE por fold"); ax[1].legend()
    guardar(fig, "fig08-validacion-cruzada.png")

    # --- modelos de referencia (fig09) ---
    ref = {"Ingenuo estacional (hace 7 días)": test["lag_7"].values,
           "Ingenuo (ayer)": test["lag_1"].values,
           "Promedio móvil de 7 días": test["ma_7"].values}
    comp = pd.DataFrame({n: metricas(y_test, np.clip(v, 0, None)) for n, v in ref.items()}
                        | {"Random Forest": m_test}).T
    base = comp.drop(index="Random Forest")
    out["linea_base"] = tabla(comp)
    out["mejora_vs_mejor_base_pct"] = {k: round((base[k].min() - m_test[k]) / base[k].min() * 100, 1)
                                       for k in ("MAE", "RMSE", "RMSLE")}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, k in zip(ax, ["MAE", "RMSE", "RMSLE"]):
        comp[k].iloc[::-1].plot(kind="barh", ax=a,
                                color=[AZUL if "Random" in i else GRIS for i in comp.index[::-1]])
        a.set_title(k)
    guardar(fig, "fig09-linea-base.png")

    # --- error por segmento (fig10) ---
    res = test[["store_nbr", "family", "dow", "onpromotion", "is_holiday", TARGET]].copy()
    res["err_abs"] = np.abs(y_test - pred)
    res["err_log2"] = (np.log1p(y_test) - np.log1p(pred)) ** 2

    def por(col, nombres=None):
        g = res.groupby(col)
        t = pd.DataFrame({"registros": g.size(), "venta_media": g[TARGET].mean(),
                          "MAE": g["err_abs"].mean(), "RMSLE": np.sqrt(g["err_log2"].mean())})
        return t.rename(index=nombres) if nombres else t

    seg = {"tienda": por("store_nbr"), "familia": por("family").sort_values("MAE", ascending=False),
           "dia": por("dow", DIAS), "promocion": por("onpromotion", {0: "Sin promoción", 1: "Con promoción"}),
           "feriado": por("is_holiday", {0: "Día normal", 1: "Feriado"})}
    out["segmentos"] = {k: tabla(v) for k, v in seg.items()}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    seg["familia"]["MAE"].iloc[::-1].plot(kind="barh", ax=ax[0], color=AZUL); ax[0].set_title("MAE por familia")
    seg["tienda"]["MAE"].plot(kind="bar", ax=ax[1], color=AZUL, rot=0); ax[1].set_title("MAE por tienda")
    seg["dia"]["MAE"].plot(kind="bar", ax=ax[2], color=AZUL, rot=45); ax[2].set_title("MAE por día de la semana")
    guardar(fig, "fig10-error-segmentos.png")

    # --- residuos (fig11) ---
    r_abs, r_log = y_test - pred, np.log1p(y_test) - np.log1p(pred)
    out["residuos"] = {
        "sesgo_medio_unidades": round(float(r_abs.mean()), 3),
        "residuo_medio_log": round(float(r_log.mean()), 4),
        "mediana_error_abs": round(float(np.median(np.abs(r_abs))), 2),
        "p90_error_abs": round(float(np.percentile(np.abs(r_abs), 90)), 2),
        "pct_error_hasta_5": round(float((np.abs(r_abs) <= 5).mean() * 100), 1),
        "pct_error_hasta_10": round(float((np.abs(r_abs) <= 10).mean() * 100), 1),
    }
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(r_log, bins=60, color=AZUL); ax[0].axvline(0, color=ROJO, ls="--", lw=1)
    ax[0].set(title="Residuos (escala log)", xlabel="log1p(real) - log1p(pred)")
    ax[1].scatter(np.log1p(pred), r_log, s=5, alpha=0.25, color=AZUL); ax[1].axhline(0, color=ROJO, ls="--", lw=1)
    ax[1].set(title="Residuo vs predicción (escala log)", xlabel="log1p(predicho)", ylabel="residuo")
    ax[2].scatter(np.log1p(y_test), np.log1p(pred), s=5, alpha=0.25, color=AZUL)
    lim = max(np.log1p(y_test).max(), np.log1p(pred).max()); ax[2].plot([0, lim], [0, lim], "--", color=ROJO, lw=1)
    ax[2].set(title="Real vs predicho (escala log)", xlabel="log1p(real)", ylabel="log1p(predicho)")
    guardar(fig, "fig11-residuos.png")

    # --- requisitos ---
    r2_cv = cv["R2"].mean()
    out["requisitos"] = {
        "RNF-01 R² >= 0.85 en prueba": [round(m_test["R2"], 4), bool(m_test["R2"] >= 0.85)],
        "RNF-02 RMSLE < 0.40": [round(m_test["RMSLE"], 4), bool(m_test["RMSLE"] < 0.40)],
        "Validez: mejora a la mejor línea base (RMSLE y MAE)":
            [None, bool(m_test["RMSLE"] < base["RMSLE"].min() and m_test["MAE"] < base["MAE"].min())],
        "Estabilidad: |R² CV - R² prueba| < 0.05": [round(abs(r2_cv - m_test["R2"]), 4),
                                                   bool(abs(r2_cv - m_test["R2"]) < 0.05)],
    }
    SALIDA.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("Tablas:", SALIDA.relative_to(RAIZ))
    print(json.dumps({k: out[k] for k in ("entrenamiento_vs_prueba", "cv_resumen", "mejora_vs_mejor_base_pct",
                                          "residuos", "requisitos")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
