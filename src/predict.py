"""Predicción con el modelo exportado (la usa la aplicación web).

Dos modos:
  - evaluar(): una fecha del histórico (2016-01-01 a 2017-08-15); devuelve la
    predicción junto a la venta real, para comparar.
  - pronosticar(): el día siguiente al histórico (2017-08-16). Los rezagos salen
    de las ventas reales anteriores; promoción y feriado los indica el usuario y
    el precio del petróleo se toma del último valor conocido.
"""
import joblib
import numpy as np
import pandas as pd

from src.features import (CSV_MUESTRA, SERIE, TARGET, TRAIN_END, TRAIN_START,
                          agregar_rezagos, agregar_variables_calendario, cargar_muestra)
from src.train import MODELO_PATH, matriz, predecir

ESTATICAS = ["family", "class", "perishable", "city", "state", "type", "cluster"]


class EntradaInvalida(ValueError):
    """Tienda, producto o fecha fuera del alcance del modelo."""


class Predictor:
    def __init__(self, modelo_path=MODELO_PATH, csv=CSV_MUESTRA):
        bundle = joblib.load(modelo_path)
        self.model, self.encoder = bundle["model"], bundle["encoder"]
        self.hist = cargar_muestra(csv)
        self.feat = agregar_rezagos(self.hist)
        self.fecha_min = pd.Timestamp(TRAIN_START)
        self.fecha_max = self.hist["date"].max()
        self.fecha_pronostico = self.fecha_max + pd.Timedelta(days=1)
        self.inicio_prueba = pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1)   # días que el modelo no vio

    # ---- catálogos para la interfaz ----
    def tiendas(self) -> pd.DataFrame:
        return (self.hist.drop_duplicates("store_nbr")[["store_nbr", "city", "type", "cluster"]]
                .sort_values("store_nbr").reset_index(drop=True))

    def productos(self) -> pd.DataFrame:
        return (self.hist.drop_duplicates("item_nbr")[["item_nbr", "family", "class", "perishable"]]
                .sort_values(["family", "item_nbr"]).reset_index(drop=True))

    # ---- validación ----
    def _serie(self, store, item) -> pd.DataFrame:
        s = self.feat[(self.feat["store_nbr"] == store) & (self.feat["item_nbr"] == item)]
        if s.empty:
            if store not in set(self.hist["store_nbr"]):
                raise EntradaInvalida(f"La tienda {store} no está en la muestra (tiendas: 1, 24, 44).")
            raise EntradaInvalida(f"El producto {item} no está en la muestra de 80 productos.")
        return s

    # ---- predicción ----
    def evaluar(self, store: int, item: int, fecha) -> dict:
        fecha = pd.Timestamp(fecha)
        if not (self.fecha_min <= fecha <= self.fecha_max):
            raise EntradaInvalida(
                f"La fecha debe estar entre {self.fecha_min.date()} y {self.fecha_max.date()} "
                f"(o usar el pronóstico del {self.fecha_pronostico.date()}).")
        fila = self._serie(store, item)
        fila = fila[fila["date"] == fecha]
        return {"fecha": fecha, **self._resultado(fila), "real": float(fila[TARGET].iloc[0]),
                "onpromotion": int(fila["onpromotion"].iloc[0]),
                "is_holiday": int(fila["is_holiday"].iloc[0])}

    def pronosticar(self, store: int, item: int, onpromotion: int = 0, is_holiday: int = 0) -> dict:
        serie = self._serie(store, item)
        ultima = serie.iloc[-1]
        nueva = {c: ultima[c] for c in SERIE + ESTATICAS + ["oil"]}
        nueva.update(date=self.fecha_pronostico, onpromotion=int(onpromotion),
                     is_holiday=int(is_holiday), transactions=np.nan, **{TARGET: np.nan})
        base = self.hist[(self.hist["store_nbr"] == store) & (self.hist["item_nbr"] == item)]
        ext = pd.concat([base, agregar_variables_calendario(pd.DataFrame([nueva]))], ignore_index=True)
        fila = agregar_rezagos(ext).iloc[[-1]]
        return {"fecha": self.fecha_pronostico, **self._resultado(fila),
                "onpromotion": int(onpromotion), "is_holiday": int(is_holiday)}

    def _resultado(self, fila: pd.DataFrame) -> dict:
        """Predicción, rango probable y promedio de la semana anterior para una fila.

        El rango va del percentil 10 al 90 de las predicciones de los árboles del
        bosque: indica cuánto discrepan entre sí, no es un intervalo de confianza formal.
        """
        X = matriz(fila, self.encoder)
        por_arbol = np.array([t.predict(X.values)[0] for t in self.model.estimators_])
        bajo, alto = np.clip(np.expm1(np.percentile(por_arbol, [10, 90])), 0, None)
        return {"prediccion": float(predecir(self.model, X)[0]), "rango": (float(bajo), float(alto)),
                "promedio_7d": float(fila["ma_7"].iloc[0])}

    def historial(self, store: int, item: int, hasta=None, dias: int = 60) -> pd.DataFrame:
        """Ventas reales y predichas de los últimos `dias` hasta la fecha indicada."""
        s = self._serie(store, item)
        hasta = pd.Timestamp(hasta) if hasta is not None else self.fecha_max
        s = s[(s["date"] <= min(hasta, self.fecha_max)) & (s["date"] >= self.fecha_min)].tail(dias)
        return pd.DataFrame({"date": s["date"].values, "real": s[TARGET].values,
                             "prediccion": predecir(self.model, matriz(s, self.encoder))})
