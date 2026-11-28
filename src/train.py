"""Entrenamiento y exportación del Random Forest.

Uso:
    python -m src.train                 # entrena con los hiperparámetros finales y exporta models/
    python -m src.train --original      # configuración original del informe (no exporta)
"""
import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder

from src.evaluate import metricas
from src.features import (CAT_COLS, FEATURES, RAIZ, TARGET, cargar_muestra,
                          construir_dataset, separar)

RANDOM_STATE = 42
MODELO_PATH = RAIZ / "models" / "rf_favorita.joblib"
META_PATH = RAIZ / "models" / "metadata.json"

PARAMS_ORIGINAL = dict(n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1)
# Hiperparámetros finales, elegidos con validación cruzada temporal (src/tuning.py,
# models/tuning.csv): su RMSLE de validación (0.6434) queda a 0.001 del mejor de la
# rejilla, muy por debajo de la variación entre folds, con el modelo más liviano de
# ese grupo (~28 MB en memoria frente a ~926 MB del original).
PARAMS_FINAL = dict(n_estimators=100, max_depth=14, min_samples_split=2, min_samples_leaf=10)


def ajustar_encoder(train: pd.DataFrame) -> OrdinalEncoder:
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(train[CAT_COLS])
    return enc


def matriz(df: pd.DataFrame, enc: OrdinalEncoder) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X[CAT_COLS] = enc.transform(df[CAT_COLS])
    return X


def entrenar(X, y_log, params: dict) -> RandomForestRegressor:
    model = RandomForestRegressor(**params, n_jobs=-1, random_state=RANDOM_STATE)
    model.fit(X, y_log)
    return model


def predecir(model, X) -> np.ndarray:
    """Predicción en unidades: transformación inversa de log1p y truncamiento en 0."""
    return np.clip(np.expm1(model.predict(X)), 0, None)


def ejecutar(params: dict, exportar: bool):
    ds = construir_dataset(cargar_muestra())
    train, test = separar(ds)
    enc = ajustar_encoder(train)
    X_train, X_test = matriz(train, enc), matriz(test, enc)

    t0 = time.time()
    model = entrenar(X_train, np.log1p(train[TARGET].values), params)
    t_fit = time.time() - t0

    m_train = metricas(train[TARGET].values, predecir(model, X_train))
    m_test = metricas(test[TARGET].values, predecir(model, X_test))
    print(f"Parámetros: {params}  (entrenamiento {t_fit:.1f} s)")
    print(pd.DataFrame({"Entrenamiento": m_train, "Prueba": m_test}).T.round(4).to_string())

    if exportar:
        MODELO_PATH.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "encoder": enc, "features": FEATURES}, MODELO_PATH, compress=3)
        meta = {
            "params": params, "random_state": RANDOM_STATE,
            "metricas_entrenamiento": m_train, "metricas_prueba": m_test,
            "registros": {"entrenamiento": len(train), "prueba": len(test)},
            "versiones": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                          "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
            "tamano_mb": round(MODELO_PATH.stat().st_size / 2**20, 2),
        }
        META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"Exportado {MODELO_PATH.relative_to(RAIZ)} ({meta['tamano_mb']} MB)")
    return model, enc, m_test


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", action="store_true", help="usa la configuración original sin exportar")
    a = ap.parse_args()
    ejecutar(PARAMS_ORIGINAL if a.original else PARAMS_FINAL, exportar=not a.original)
