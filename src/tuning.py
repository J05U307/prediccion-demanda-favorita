"""Selección de hiperparámetros con validación cruzada temporal.

Solo usa el conjunto de entrenamiento (hasta TRAIN_END): la prueba no interviene
en la elección. Mismo esquema que el cuaderno: 5 folds de ventanas expansivas,
60 días de validación cada uno, divididos por fecha.

Uso:  python -m src.tuning      -> escribe models/tuning.csv
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.evaluate import metricas
from src.features import RAIZ, TARGET, cargar_muestra, construir_dataset, separar
from src.train import ajustar_encoder, entrenar, matriz, predecir

BYTES_POR_NODO = 72   # estructura Node de sklearn (64 B) + valor de la hoja (8 B)

GRID = {
    "max_depth": [None, 20, 14],
    "min_samples_leaf": [1, 5, 10, 20],
}


def folds_temporales(train, n_splits=5, test_size=60):
    fechas = np.sort(train["date"].unique())
    filas = train["date"].values
    for i_tr, i_va in TimeSeriesSplit(n_splits=n_splits, test_size=test_size).split(fechas):
        yield np.isin(filas, fechas[i_tr]), np.isin(filas, fechas[i_va])


def main():
    train, _ = separar(construir_dataset(cargar_muestra()))
    X = matriz(train, ajustar_encoder(train))
    y = train[TARGET].values
    y_log = np.log1p(y)
    folds = list(folds_temporales(train))

    resultados = []
    for depth, leaf in itertools.product(GRID["max_depth"], GRID["min_samples_leaf"]):
        params = dict(n_estimators=100, max_depth=depth, min_samples_split=2, min_samples_leaf=leaf)
        t0 = time.time()
        por_fold = []
        for m_tr, m_va in folds:
            rf = entrenar(X[m_tr], y_log[m_tr], params)
            por_fold.append(metricas(y[m_va], predecir(rf, X[m_va])))
        # tamaño estimado en memoria del modelo entrenado con todo el entrenamiento
        rf = entrenar(X, y_log, params)
        nodos = sum(e.tree_.node_count for e in rf.estimators_)
        cv = pd.DataFrame(por_fold)
        fila = {"max_depth": depth if depth else "None", "min_samples_leaf": leaf,
                **{f"cv_{k}": cv[k].mean() for k in cv}, "cv_R2_sd": cv["R2"].std(),
                "nodos": nodos, "memoria_mb": nodos * BYTES_POR_NODO / 2**20,
                "segundos": time.time() - t0}
        resultados.append(fila)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()}, flush=True)

    out = pd.DataFrame(resultados).sort_values("cv_RMSLE")
    out.to_csv(RAIZ / "models" / "tuning.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
