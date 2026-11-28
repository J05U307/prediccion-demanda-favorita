"""
Genera una submuestra documentada del dataset Corporacion Favorita
Grocery Sales Forecasting para el proyecto (Random Forest Regressor).

Salida:
  - data/muestra_favorita.csv.gz  (rejilla diaria cruda, para Google Colab)
  - weka/weka_train.arff        (entrenamiento con features, para WEKA)
  - weka/weka_test.arff         (prueba con features, para WEKA)

Diseno de la muestra (documentado en el informe):
  - Tiendas: [1, 24, 44] (Quito D, Guayaquil D, Quito A)
  - Items:   los 80 productos con mas unidades vendidas en todo el dataset
  - Rejilla: 2015-11-01 a 2017-08-15 (la historia previa sirve para calcular rezagos)
  - Split:   entrenamiento 2016-01-01..2017-05-31 ; prueba 2017-06-01..2017-08-15

El CSV conserva las ventas crudas (puede haber devoluciones negativas) y NO
incluye variables de rezago: el notebook de Colab las calcula. El ARFF, en
cambio, ya incluye rezagos y promedios moviles (el mismo calculo), porque WEKA
no los genera por si solo.
"""
import duckdb
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATOS = BASE / "data" / "raw"   # archivos originales de Kaggle (no se suben)
SALIDA = BASE / "data"
WEKA = BASE / "weka"
TRAIN_CSV = DATOS / "train.csv"

STORES = [1, 24, 44]
N_TOP_ITEMS = 80
FEATURE_START = "2015-11-01"   # inicio de la rejilla (historia para lags)
SAMPLE_START = "2016-01-01"
SAMPLE_END = "2017-08-15"
TRAIN_END = "2017-05-31"

CATEG = ["family", "city", "state", "type"]


def cargar_rejilla():
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")

    top_items = con.execute(
        f"SELECT item_nbr FROM '{TRAIN_CSV}' GROUP BY 1 "
        f"ORDER BY sum(unit_sales) DESC LIMIT {N_TOP_ITEMS}"
    ).df()["item_nbr"].tolist()
    print(f"[1] Top {N_TOP_ITEMS} items por unidades vendidas")

    stores_sql = ",".join(map(str, STORES))
    items_sql = ",".join(map(str, top_items))

    ventas = con.execute(f"""
        SELECT date, store_nbr, item_nbr, unit_sales, onpromotion
        FROM '{TRAIN_CSV}'
        WHERE store_nbr IN ({stores_sql}) AND item_nbr IN ({items_sql})
          AND date >= DATE '{FEATURE_START}' AND date <= DATE '{SAMPLE_END}'
    """).df()
    ventas["date"] = pd.to_datetime(ventas["date"])
    print(f"[2] Filas de ventas filtradas: {len(ventas):,}")

    fechas = pd.date_range(FEATURE_START, SAMPLE_END, freq="D")
    grid = pd.MultiIndex.from_product(
        [STORES, top_items, fechas], names=["store_nbr", "item_nbr", "date"]
    ).to_frame(index=False)

    df = grid.merge(ventas, on=["store_nbr", "item_nbr", "date"], how="left")
    df["unit_sales"] = df["unit_sales"].fillna(0.0)   # dia sin fila = sin venta
    df["onpromotion"] = (
        df["onpromotion"].astype("string").str.lower().eq("true")
        .fillna(False).astype(int)
    )
    print(f"[3] Rejilla diaria completa: {len(df):,} filas")

    df = df.merge(pd.read_csv(DATOS / "items.csv"), on="item_nbr", how="left")
    df = df.merge(pd.read_csv(DATOS / "stores.csv"), on="store_nbr", how="left")
    return df


def agregar_exogenas(df):
    # petroleo: reindexar al calendario diario y rellenar faltantes
    oil = pd.read_csv(DATOS / "oil.csv", parse_dates=["date"]).rename(
        columns={"dcoilwtico": "oil"}
    ).set_index("date").sort_index()
    full = pd.date_range(FEATURE_START, SAMPLE_END, freq="D")
    oil = oil.reindex(full)
    oil["oil"] = oil["oil"].ffill().bfill()
    df = df.merge(oil[["oil"]], left_on="date", right_index=True, how="left")

    # transacciones de la tienda (se rezaga en el modelado)
    trx = pd.read_csv(DATOS / "transactions.csv", parse_dates=["date"])
    df = df.merge(trx, on=["store_nbr", "date"], how="left")
    df["transactions"] = df["transactions"].fillna(0)

    # feriados nacionales y locales que coinciden con ciudad/estado de la tienda
    hol = pd.read_csv(DATOS / "holidays_events.csv", parse_dates=["date"])
    hol = hol[hol["transferred"] == False]  # noqa: E712
    nales = set(hol.loc[hol["locale"] == "National", "date"])
    locales = set(zip(hol.loc[hol["locale"] != "National", "locale_name"],
                      hol.loc[hol["locale"] != "National", "date"]))
    df["is_holiday"] = [
        1 if (d in nales) or ((c, d) in locales) or ((s, d) in locales) else 0
        for c, s, d in zip(df["city"], df["state"], df["date"])
    ]

    # calendario
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def escribir_csv(df):
    cols = ["date", "store_nbr", "item_nbr", "family", "class", "perishable",
            "city", "state", "type", "cluster", "dow", "month", "day",
            "is_weekend", "is_holiday", "onpromotion", "oil", "transactions",
            "unit_sales", "set"]
    out = df[cols]
    path = SALIDA / "muestra_favorita.csv.gz"
    out.to_csv(path, index=False)
    print(f"[CSV] {path} -> {len(out):,} filas (incluye historia previa)")


def con_rezagos(df):
    df = df.copy()
    df["unit_sales"] = df["unit_sales"].clip(lower=0)     # devoluciones -> 0
    df = df.sort_values(["store_nbr", "item_nbr", "date"]).reset_index(drop=True)
    g = df.groupby(["store_nbr", "item_nbr"], sort=False)["unit_sales"]
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    df["ma_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["ma_14"] = g.transform(lambda s: s.shift(1).rolling(14).mean())
    df["ma_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    df["transactions_lag1"] = df.groupby(["store_nbr", "item_nbr"], sort=False)[
        "transactions"].shift(1)
    df = df[df["date"] >= SAMPLE_START].dropna(subset=["ma_28"]).reset_index(drop=True)
    return df


def _opts(values, quoted):
    vals = sorted(set(values))
    return ",".join(f"'{v}'" if quoted else str(v) for v in vals)


def escribir_arff(df):
    nominales = ["store_nbr", "item_nbr", "family", "class", "perishable",
                 "city", "state", "type", "cluster", "is_weekend",
                 "is_holiday", "onpromotion"]
    numericas = ["dow", "month", "day", "oil", "lag_1", "lag_7", "lag_14",
                 "ma_7", "ma_14", "ma_28", "transactions_lag1"]

    header = ["@relation favorita_muestra", ""]
    for c in nominales:
        header.append(f"@attribute {c} {{{_opts(df[c].dropna().unique(), c in CATEG)}}}")
    for c in numericas:
        header.append(f"@attribute {c} numeric")
    header.append("@attribute unit_sales numeric")
    header += ["", "@data"]
    header = "\n".join(header)

    def fila(r):
        vals = [(f"'{r[c]}'" if c in CATEG else str(r[c])) for c in nominales]
        vals += [repr(round(float(r[c]), 6)) for c in numericas]
        vals.append(repr(round(float(r["unit_sales"]), 6)))
        return ",".join(vals)

    for s in ("train", "test"):
        sub = df[df["set"] == s]
        path = WEKA / f"weka_{s}.arff"
        with open(path, "w", encoding="utf-8") as f:
            f.write(header + "\n")
            f.write("\n".join(fila(r) for _, r in sub.iterrows()) + "\n")
        print(f"[ARFF] {path} -> {len(sub):,} instancias")


def main():
    df = cargar_rejilla()
    df = agregar_exogenas(df)
    df["set"] = np.where(
        df["date"] < SAMPLE_START, "hist",
        np.where(df["date"] <= TRAIN_END, "train", "test"))
    escribir_csv(df)

    print("\nResumen de la muestra (todas las filas):")
    print(df["set"].value_counts().to_string())
    for s in ("train", "test"):
        sub = df[df["set"] == s]
        if len(sub):
            print(f"  {s}: {sub['date'].min().date()} -> {sub['date'].max().date()} "
                  f"| {len(sub):,} filas")
    print("Nulos:", df.drop(columns=["date"]).isna().sum().sum())
    print("Devoluciones (unit_sales<0):", int((df["unit_sales"] < 0).sum()))

    escribir_arff(con_rezagos(df))


if __name__ == "__main__":
    main()
