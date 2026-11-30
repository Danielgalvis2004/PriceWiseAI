
import pandas as pd
from pathlib import Path

RAW = Path("datalake/raw/prices.parquet")
SERIES = Path("datalake/processed/series_utiles.csv")
SALIDA = Path("datalake/processed/datos_ml.csv")

columnas = [
    "product_code", "location_id",
    "date", "price", "currency"
]

df = pd.read_parquet(RAW, columns=columnas)
seleccion = pd.read_csv(
    SERIES, dtype={"product_code": "string"}
)[["product_code", "location_id"]]

df["product_code"] = df["product_code"].astype("string")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")

df = df.dropna(
    subset=["product_code", "location_id", "date", "price"]
)

df = df[
    (df["currency"] == "EUR") &
    (df["price"] > 0)
].copy()

df = df.merge(
    seleccion,
    on=["product_code", "location_id"],
    how="inner"
)

# Una observacion por fecha, producto y tienda.
df = (
    df.groupby(
        ["product_code", "location_id", "date"],
        as_index=False
    )["price"]
    .median()
)

df = df.sort_values(
    ["product_code", "location_id", "date"]
)

grupo = df.groupby(
    ["product_code", "location_id"],
    sort=False
)

# Variables disponibles al momento de predecir.
df["precio_anterior"] = grupo["price"].shift(1)
df["precio_hace_2"] = grupo["price"].shift(2)
df["fecha_anterior"] = grupo["date"].shift(1)

df["dias_desde_anterior"] = (
    df["date"] - df["fecha_anterior"]
).dt.days

df["mes"] = df["date"].dt.month
df["dia_semana"] = df["date"].dt.dayofweek

# El precio de la fila actual es el objetivo a predecir.
df = df.dropna(
    subset=[
        "precio_anterior",
        "precio_hace_2",
        "dias_desde_anterior"
    ]
)

df = df[
    df["dias_desde_anterior"] > 0
].copy()

SALIDA.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(SALIDA, index=False)

print("Registros preparados:", len(df))
print("Series utilizadas:",
      df[["product_code", "location_id"]]
      .drop_duplicates().shape[0])

print("Fecha inicial:", df["date"].min())
print("Fecha final:", df["date"].max())
print("Archivo:", SALIDA)
