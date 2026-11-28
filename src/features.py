"""Carga, limpieza e ingeniería de características.

Es la única implementación del cálculo de variables: la usan el entrenamiento,
la evaluación y la aplicación web, para que todos produzcan exactamente lo mismo.
"""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CSV_MUESTRA = RAIZ / "data" / "muestra_favorita.csv.gz"   # pandas lo lee comprimido

TRAIN_START = "2016-01-01"   # la historia previa (desde 2015-11-01) solo sirve para los rezagos
TRAIN_END = "2017-05-31"     # entrenamiento hasta esta fecha; prueba desde el día siguiente
SERIE = ["store_nbr", "item_nbr"]

CAT_COLS = ["store_nbr", "item_nbr", "family", "city", "state", "type"]
NUM_COLS = ["class", "perishable", "cluster", "dow", "month", "day",
            "is_weekend", "is_holiday", "onpromotion", "oil",
            "lag_1", "lag_7", "lag_14", "ma_7", "ma_14", "ma_28",
            "transactions_lag1"]
FEATURES = CAT_COLS + NUM_COLS
TARGET = "unit_sales"


def cargar_muestra(path=CSV_MUESTRA) -> pd.DataFrame:
    """Lee la muestra y aplica la limpieza: devoluciones (ventas negativas) -> 0."""
    df = pd.read_csv(path, parse_dates=["date"])
    df[TARGET] = df[TARGET].clip(lower=0)
    return df


def agregar_variables_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """dow, month, day e is_weekend a partir de la fecha (lunes = 0)."""
    df = df.copy()
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def agregar_rezagos(df: pd.DataFrame) -> pd.DataFrame:
    """Rezagos y promedios móviles por tienda-producto.

    Todos usan solo información anterior a la fecha de la fila (shift), para
    evitar fuga de información. Requiere series diarias continuas, lo que se
    verifica en las pruebas.
    """
    df = df.sort_values(SERIE + ["date"]).reset_index(drop=True)
    g = df.groupby(SERIE, sort=False)[TARGET]
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    for w in (7, 14, 28):
        df[f"ma_{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w).mean())
    df["transactions_lag1"] = df.groupby(SERIE, sort=False)["transactions"].shift(1)
    return df


def construir_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset de modelado: variables completas desde TRAIN_START."""
    df = agregar_rezagos(df)
    return df[df["date"] >= TRAIN_START].dropna(subset=["ma_28"]).reset_index(drop=True)


def separar(ds: pd.DataFrame):
    """Separación cronológica en entrenamiento y prueba."""
    train = ds[ds["date"] <= TRAIN_END].reset_index(drop=True)
    test = ds[ds["date"] > TRAIN_END].reset_index(drop=True)
    return train, test
