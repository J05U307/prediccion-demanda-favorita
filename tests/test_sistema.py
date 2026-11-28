"""Pruebas automáticas del sistema (T1 a T6 del informe, sección 7.1.3)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluate import metricas, rmsle
from src.features import (SERIE, TARGET, agregar_rezagos, cargar_muestra,
                          construir_dataset, separar)
from src.predict import EntradaInvalida, Predictor
from src.train import META_PATH, matriz, predecir


@pytest.fixture(scope="session")
def muestra():
    return cargar_muestra()


@pytest.fixture(scope="session")
def predictor():
    return Predictor()


def test_series_diarias_continuas(muestra):
    """Precondición de T1: sin días faltantes, shift(1) equivale a 'el día anterior'."""
    dias = (muestra["date"].max() - muestra["date"].min()).days + 1
    assert muestra.groupby(SERIE)["date"].nunique().eq(dias).all()
    assert len(muestra) == dias * muestra.groupby(SERIE).ngroups


def test_t1_rezagos_sin_fuga():
    """T1: lag_1 es la venta del día anterior y ma_7 no incluye el día actual."""
    fechas = pd.date_range("2017-01-01", periods=10)
    df = pd.DataFrame({"date": fechas, "store_nbr": 1, "item_nbr": 1,
                       TARGET: np.arange(10, dtype=float), "transactions": 100.0})
    r = agregar_rezagos(df)
    assert r.loc[5, "lag_1"] == 4
    assert r.loc[7, "lag_7"] == 0
    assert r.loc[7, "ma_7"] == pytest.approx(np.mean(range(0, 7)))   # días 0..6, no el 7
    assert np.isnan(r.loc[0, "lag_1"])


def test_t2_separacion_cronologica(muestra):
    """T2: la fecha máxima de entrenamiento es menor que la mínima de prueba."""
    train, test = separar(construir_dataset(muestra))
    assert train["date"].max() < test["date"].min()
    assert (len(train), len(test)) == (124_080, 18_240)


def test_t3_metricas_caso_simple():
    """T3: RMSLE y R² coinciden con valores calculados a mano."""
    y, p = np.array([0.0, np.e - 1]), np.array([0.0, 0.0])
    assert rmsle(y, p) == pytest.approx(np.sqrt(0.5))
    m = metricas(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert m["MAE"] == pytest.approx(1 / 3)
    assert m["R2"] == pytest.approx(1 - 1 / 2)


def test_t4_prediccion_valida(predictor):
    """T4: un único número no negativo por consulta, en ambos modos."""
    for r in (predictor.evaluar(1, 1503844, "2017-07-01"),
              predictor.pronosticar(24, 1503844, onpromotion=1)):
        assert isinstance(r["prediccion"], float) and r["prediccion"] >= 0


@pytest.mark.parametrize("args", [(99, 1503844, "2017-07-01"),     # tienda inexistente
                                  (1, 123, "2017-07-01"),          # producto inexistente
                                  (1, 1503844, "2019-01-01"),      # fecha fuera de rango
                                  (1, 1503844, "2015-12-01")])     # sin historia suficiente
def test_t5_entradas_invalidas(predictor, args):
    """T5: entradas fuera de alcance producen un mensaje claro, no un error inesperado."""
    with pytest.raises(EntradaInvalida, match=r"\S"):
        predictor.evaluar(*args)


def test_t6_regresion_del_modelo(predictor, muestra):
    """T6: el modelo exportado reproduce las métricas registradas en la prueba."""
    _, test = separar(construir_dataset(muestra))
    m = metricas(test[TARGET].values, predecir(predictor.model, matriz(test, predictor.encoder)))
    esperado = json.loads(META_PATH.read_text())["metricas_prueba"]
    for k in ("MAE", "R2", "RMSLE"):
        assert m[k] == pytest.approx(esperado[k], abs=1e-3)
