
import os
from pathlib import Path

import joblib
import pandas as pd
import psycopg
from psycopg.rows import dict_row

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field


# ==========================================
# CONFIGURACION
# ==========================================

app = FastAPI(
    title="PriceWise AI",
    version="2.0",
    description=(
        "API para consultar precios reales en PostgreSQL "
        "y estimar el siguiente precio observado."
    )
)


MODELOS = Path(
    os.getenv(
        "MODELS_DIR",
        str(Path(__file__).resolve().parents[2] / "models")
        if len(Path(__file__).resolve().parents) > 2
        else "/models"
    )
)


DATABASE_URL = os.getenv("DATABASE_URL", "").replace(
    "postgresql+psycopg://",
    "postgresql://",
    1
)

modelos = {}


def conectar_bd():
    if not DATABASE_URL:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL no esta configurada"
        )

    try:
        return psycopg.connect(
            DATABASE_URL,
            row_factory=dict_row,
            connect_timeout=5
        )
    except psycopg.Error as error:
        raise HTTPException(
            status_code=503,
            detail="No se pudo conectar a PostgreSQL"
        ) from error


def consultar(sql, parametros=()):
    try:
        with conectar_bd() as conexion:
            with conexion.cursor() as cursor:
                cursor.execute(sql, parametros)
                return cursor.fetchall()
    except HTTPException:
        raise
    except psycopg.Error as error:
        raise HTTPException(
            status_code=503,
            detail="Error consultando PostgreSQL"
        ) from error


# ==========================================
# MODELOS
# ==========================================

class EntradaPrecio(BaseModel):
    precio_anterior: float = Field(gt=0)
    precio_hace_2: float = Field(gt=0)
    modelo: str = "ultimo_precio"


@app.on_event("startup")
def cargar_modelos():
    modelos.clear()

    for nombre in (
        "random_forest",
        "gradient_boosting"
    ):
        ruta = MODELOS / f"{nombre}.joblib"

        if ruta.exists():
            modelos[nombre] = joblib.load(ruta)
            print(f"Modelo cargado: {nombre}")
        else:
            print(f"AVISO: no se encontro {ruta}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelos_cargados": list(modelos.keys())
    }


@app.post("/predict")
def predict(entrada: EntradaPrecio):

    if entrada.modelo == "ultimo_precio":
        prediccion = entrada.precio_anterior

    elif entrada.modelo in modelos:
        datos = pd.DataFrame([{
            "precio_anterior": entrada.precio_anterior,
            "precio_hace_2": entrada.precio_hace_2
        }])

        prediccion = float(
            modelos[entrada.modelo].predict(datos)[0]
        )

    else:
        raise HTTPException(
            status_code=400,
            detail="Modelo no disponible"
        )

    return {
        "modelo": entrada.modelo,
        "precio_estimado": round(
            float(prediccion), 2
        ),
        "moneda": "EUR",
        "objetivo": "siguiente_precio_observado"
    }


# ==========================================
# CONSULTAS A POSTGRESQL
# ==========================================

@app.get("/datos/resumen")
def resumen():

    filas = consultar("""
        SELECT
            (SELECT COUNT(*)
             FROM pricewise_comparador)
                AS registros_comparador,

            (SELECT COUNT(DISTINCT product_code)
             FROM pricewise_comparador)
                AS productos_comparables,

            (SELECT COUNT(DISTINCT location_id)
             FROM pricewise_comparador)
                AS establecimientos,

            (SELECT COUNT(*)
             FROM pricewise_historial)
                AS registros_historial
    """)

    return filas[0]


@app.get("/datos/productos")
def buscar_productos(
    buscar: str = "",
    limite: int = Query(
        default=30, ge=1, le=100
    )
):
    filas = consultar(
        """
        SELECT
            product_code,
            MIN(nombre_producto) AS nombre_producto,
            COUNT(*) AS establecimientos
        FROM pricewise_comparador
        WHERE
            nombre_producto ILIKE %s
            OR product_code ILIKE %s
        GROUP BY product_code
        ORDER BY establecimientos DESC,
                 nombre_producto
        LIMIT %s
        """,
        (
            f"%{buscar}%",
            f"%{buscar}%",
            limite
        )
    )

    return filas


@app.get("/datos/comparador/{codigo}")
def comparar_producto(codigo: str):

    filas = consultar(
        """
        SELECT
            product_code,
            nombre_producto,
            location_id,
            nombre_tienda,
            price_eur AS price,
            fecha AS date
        FROM pricewise_comparador
        WHERE product_code = %s
        ORDER BY price_eur ASC
        """,
        (codigo,)
    )

    if not filas:
        raise HTTPException(
            status_code=404,
            detail="Producto no encontrado"
        )

    return filas


@app.get("/datos/historial/{codigo}")
def obtener_historial(codigo: str):

    filas = consultar(
        """
        SELECT
            product_code,
            nombre_producto,
            location_id,
            nombre_tienda,
            price_eur AS price,
            fecha AS date
        FROM pricewise_historial
        WHERE product_code = %s
        ORDER BY location_id, fecha
        """,
        (codigo,)
    )

    return filas


@app.get("/datos/productos-ml")
def productos_con_historial(
    buscar: str = "",
    limite: int = Query(
        default=30, ge=1, le=100
    )
):
    return consultar(
        """
        SELECT
            product_code,
            MIN(nombre_producto) AS nombre_producto,
            COUNT(DISTINCT location_id)
                AS establecimientos
        FROM pricewise_historial
        WHERE
            nombre_producto ILIKE %s
            OR product_code ILIKE %s
        GROUP BY product_code
        ORDER BY nombre_producto
        LIMIT %s
        """,
        (
            f"%{buscar}%",
            f"%{buscar}%",
            limite
        )
    )
