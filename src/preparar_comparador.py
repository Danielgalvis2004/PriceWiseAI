
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]

ORIGEN = RAIZ / "datalake/raw/prices.parquet"
DESTINO = RAIZ / "datalake/processed/comparador.csv"

print("Preparando comparador de precios reales...")

columnas = [
    "product_code",
    "product_name",
    "product_product_name",
    "location_id",
    "location_osm_name",
    "location_osm_display_name",
    "price",
    "date",
]

# Revisar si la fuente incluye moneda
columnas_disponibles = pd.read_parquet(
    ORIGEN
).columns.tolist()

columna_moneda = next(
    (
        c for c in ["currency", "price_currency"]
        if c in columnas_disponibles
    ),
    None
)

if columna_moneda:
    columnas.append(columna_moneda)

df = pd.read_parquet(ORIGEN, columns=columnas)

# Evitar mezclar monedas
if columna_moneda:
    df = df[
        df[columna_moneda].astype(str).str.upper() == "EUR"
    ].copy()
else:
    raise ValueError(
        "No se encontro la columna de moneda. "
        "Es necesario verificarla antes de convertir a COP."
    )

df["product_code"] = df["product_code"].astype("string")

df["price"] = pd.to_numeric(
    df["price"], errors="coerce"
)

df["date"] = pd.to_datetime(
    df["date"], errors="coerce", utc=True
).dt.tz_localize(None)

df["location_id"] = pd.to_numeric(
    df["location_id"], errors="coerce"
)

df = df.dropna(
    subset=[
        "product_code",
        "location_id",
        "price",
        "date"
    ]
)

df = df[df["price"] > 0].copy()

# Recuperar nombres reales
df["nombre_producto"] = (
    df["product_name"]
    .combine_first(df["product_product_name"])
)

df["nombre_tienda"] = (
    df["location_osm_name"]
    .combine_first(df["location_osm_display_name"])
)

df["nombre_producto"] = (
    df["nombre_producto"]
    .fillna("Producto " + df["product_code"].astype(str))
)

df["nombre_tienda"] = (
    df["nombre_tienda"]
    .fillna(
        "Establecimiento "
        + df["location_id"].astype(int).astype(str)
    )
)

# Ultima observacion disponible en cada establecimiento
df = df.sort_values("date")

ultimos = df.drop_duplicates(
    subset=["product_code", "location_id"],
    keep="last"
).copy()

# Solo productos que realmente aparecen en varias tiendas
conteo = ultimos.groupby(
    "product_code"
)["location_id"].transform("nunique")

comparables = ultimos[conteo >= 2].copy()

# Conversión orientativa, no histórica
TASA_EUR_COP = 3815.20
comparables["precio_cop"] = (
    comparables["price"] * TASA_EUR_COP
)

comparables = comparables[
    [
        "product_code",
        "nombre_producto",
        "location_id",
        "nombre_tienda",
        "price",
        "precio_cop",
        "date",
    ]
]

DESTINO.parent.mkdir(parents=True, exist_ok=True)

comparables.to_csv(
    DESTINO,
    index=False,
    encoding="utf-8"
)

print("\nCOMPARADOR PREPARADO")
print("----------------------------")
print("Registros:", len(comparables))
print(
    "Productos comparables:",
    comparables["product_code"].nunique()
)
print(
    "Establecimientos:",
    comparables["location_id"].nunique()
)
print("Archivo:", DESTINO)

# Mostrar un ejemplo real
ejemplo = comparables[
    comparables["nombre_producto"]
    .str.contains("Nutella", case=False, na=False)
]

print("\nEJEMPLO: NUTELLA")
print(
    ejemplo[
        ["nombre_producto", "nombre_tienda", "price", "date"]
    ].head(10).to_string(index=False)
)
