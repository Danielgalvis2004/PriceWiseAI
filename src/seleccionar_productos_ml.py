
import pandas as pd
from pathlib import Path

RUTA = "datalake/raw/prices.parquet"

print("Leyendo datos reales...")

columnas = [
    "product_code",
    "product_name",
    "location_id",
    "date",
    "price",
    "currency",
]

df = pd.read_parquet(RUTA, columns=columnas)

# Limpiar campos esenciales
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["price"] = pd.to_numeric(df["price"], errors="coerce")

df = df.dropna(
    subset=["product_code", "location_id", "date", "price"]
)

df = df[
    (df["price"] > 0) &
    (df["currency"] == "EUR")
].copy()

# Identificar series producto-tienda
resumen = (
    df.groupby(["product_code", "location_id"])
    .agg(
        observaciones=("price", "count"),
        fechas_distintas=("date", "nunique"),
        primera_fecha=("date", "min"),
        ultima_fecha=("date", "max"),
    )
    .reset_index()
)

# Exigir al menos 8 fechas diferentes
series_utiles = resumen[
    resumen["fechas_distintas"] >= 8
].copy()

series_utiles = series_utiles.sort_values(
    "fechas_distintas",
    ascending=False
)

print("\nObservaciones validas:", len(df))
print("Series producto-tienda:", len(resumen))
print("Series con 8 o mas fechas:", len(series_utiles))

print("\nMejores 10 series:")
print(series_utiles.head(10).to_string(index=False))

# Guardar resultados
salida = Path("datalake/processed")
salida.mkdir(parents=True, exist_ok=True)

series_utiles.to_csv(
    salida / "series_utiles.csv",
    index=False
)

print("\nArchivo creado: datalake/processed/series_utiles.csv")
