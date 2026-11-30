
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]

ARCHIVO_ORIGINAL = RAIZ / "datalake/raw/prices.parquet"
ARCHIVO_ML = RAIZ / "datalake/processed/datos_ml.csv"
ARCHIVO_SALIDA = RAIZ / "datalake/processed/datos_ml_completos.csv"

print("Leyendo nombres reales de productos y tiendas...")

columnas = [
    "product_code",
    "product_name",
    "product_product_name",
    "location_id",
    "location_osm_name",
    "location_osm_display_name",
]

original = pd.read_parquet(
    ARCHIVO_ORIGINAL,
    columns=columnas
)

datos_ml = pd.read_csv(
    ARCHIVO_ML,
    dtype={"product_code": "string"}
)

original["product_code"] = original["product_code"].astype("string")
datos_ml["product_code"] = datos_ml["product_code"].astype("string")

original["location_id"] = pd.to_numeric(
    original["location_id"], errors="coerce"
)

datos_ml["location_id"] = pd.to_numeric(
    datos_ml["location_id"], errors="coerce"
)

def primer_valor_valido(serie):
    for valor in serie.dropna():
        texto = str(valor).strip()
        if texto and texto.lower() not in ("nan", "none"):
            return texto
    return None

original["nombre_producto"] = (
    original["product_name"]
    .combine_first(original["product_product_name"])
)

original["nombre_tienda"] = (
    original["location_osm_name"]
    .combine_first(original["location_osm_display_name"])
)

nombres_productos = (
    original.groupby("product_code", dropna=True)["nombre_producto"]
    .agg(primer_valor_valido)
    .reset_index()
)

nombres_tiendas = (
    original.groupby("location_id", dropna=True)["nombre_tienda"]
    .agg(primer_valor_valido)
    .reset_index()
)

datos_ml = datos_ml.merge(
    nombres_productos,
    on="product_code",
    how="left",
    validate="many_to_one"
)

datos_ml = datos_ml.merge(
    nombres_tiendas,
    on="location_id",
    how="left",
    validate="many_to_one"
)

datos_ml["nombre_producto"] = datos_ml["nombre_producto"].fillna(
    "Producto " + datos_ml["product_code"].astype(str)
)

datos_ml["nombre_tienda"] = datos_ml["nombre_tienda"].fillna(
    "Establecimiento " + datos_ml["location_id"].astype(str)
)

ARCHIVO_SALIDA.parent.mkdir(
    parents=True, exist_ok=True
)

datos_ml.to_csv(
    ARCHIVO_SALIDA,
    index=False,
    encoding="utf-8"
)

print("\nPROCESO COMPLETADO")
print("Registros:", len(datos_ml))
print("Productos diferentes:", datos_ml["product_code"].nunique())
print("Tiendas diferentes:", datos_ml["location_id"].nunique())

print("\nEjemplos de nombres:")
print(
    datos_ml[
        ["nombre_producto", "nombre_tienda"]
    ].drop_duplicates().head(10).to_string(index=False)
)

print("\nArchivo creado:", ARCHIVO_SALIDA)
