
import csv
import os
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import psycopg


# ==========================================
# CONFIGURACION
# ==========================================

DATALAKE = Path(
    os.getenv("DATALAKE_DIR", "/datalake/processed")
)

DATABASE_URL = os.environ["DATABASE_URL"].replace(
    "postgresql+psycopg://",
    "postgresql://",
    1
)

COMPARADOR = DATALAKE / "comparador.csv"
HISTORIAL = DATALAKE / "datos_ml_completos.csv"


# ==========================================
# CREAR TABLAS
# ==========================================

SQL_TABLAS = """
CREATE TABLE IF NOT EXISTS pricewise_comparador (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    product_code TEXT NOT NULL,
    nombre_producto TEXT,
    location_id BIGINT NOT NULL,
    nombre_tienda TEXT,
    price_eur NUMERIC(14, 4) NOT NULL,
    fecha DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS pricewise_historial (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    product_code TEXT NOT NULL,
    nombre_producto TEXT,
    location_id BIGINT NOT NULL,
    nombre_tienda TEXT,
    price_eur NUMERIC(14, 4) NOT NULL,
    fecha DATE NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pw_comp_producto
ON pricewise_comparador(product_code);

CREATE INDEX IF NOT EXISTS idx_pw_hist_producto_tienda
ON pricewise_historial(product_code, location_id, fecha);
"""


# ==========================================
# LEER Y VALIDAR DATOS
# ==========================================

def leer_registros(ruta):
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo: {ruta}"
        )

    with ruta.open(
        "r", encoding="utf-8-sig", newline=""
    ) as archivo:

        lector = csv.DictReader(archivo)

        requeridas = {
            "product_code",
            "nombre_producto",
            "location_id",
            "nombre_tienda",
            "price",
            "date"
        }

        if not requeridas.issubset(
            set(lector.fieldnames or [])
        ):
            raise ValueError(
                f"Faltan columnas en {ruta.name}. "
                f"Disponibles: {lector.fieldnames}"
            )

        for numero, fila in enumerate(lector, start=2):
            try:
                codigo = str(
                    fila["product_code"]
                ).strip()

                if not codigo:
                    raise ValueError(
                        "Código de producto vacío"
                    )

                location_id = int(
                    Decimal(fila["location_id"])
                )

                precio = Decimal(
                    fila["price"]
                )

                if not precio.is_finite() or precio <= 0:
                    raise ValueError(
                        "Precio inválido"
                    )

                fecha = date.fromisoformat(
                    fila["date"][:10]
                )

                yield (
                    codigo,
                    fila["nombre_producto"],
                    location_id,
                    fila["nombre_tienda"],
                    precio,
                    fecha
                )

            except (
                ValueError,
                TypeError,
                InvalidOperation,
                KeyError
            ) as error:
                raise ValueError(
                    f"Error en {ruta.name}, "
                    f"fila {numero}: {error}"
                ) from error


# ==========================================
# CARGA EFICIENTE A POSTGRESQL
# ==========================================

def cargar_tabla(cursor, tabla, ruta):
    columnas = (
        "product_code, nombre_producto, "
        "location_id, nombre_tienda, "
        "price_eur, fecha"
    )

    instruccion = (
        f"COPY {tabla} ({columnas}) "
        "FROM STDIN"
    )

    total = 0

    with cursor.copy(instruccion) as copia:
        for registro in leer_registros(ruta):
            copia.write_row(registro)
            total += 1

    return total


def main():
    print("Iniciando ETL de PriceWise AI...")

    # Todo ocurre en una transaccion.
    # Si hay un error, no se confirma una carga parcial.
    with psycopg.connect(DATABASE_URL) as conexion:

        with conexion.cursor() as cursor:

            cursor.execute(SQL_TABLAS)

            # Carga reproducible, sin duplicados al
            # ejecutar el ETL nuevamente.
            cursor.execute(
                "TRUNCATE TABLE "
                "pricewise_comparador, "
                "pricewise_historial "
                "RESTART IDENTITY"
            )

            total_comparador = cargar_tabla(
                cursor,
                "pricewise_comparador",
                COMPARADOR
            )

            total_historial = cargar_tabla(
                cursor,
                "pricewise_historial",
                HISTORIAL
            )

            cursor.execute(
                "SELECT COUNT(*) "
                "FROM pricewise_comparador"
            )
            verificados_comparador = cursor.fetchone()[0]

            cursor.execute(
                "SELECT COUNT(*) "
                "FROM pricewise_historial"
            )
            verificados_historial = cursor.fetchone()[0]

            if (
                verificados_comparador != total_comparador
                or verificados_historial != total_historial
            ):
                raise RuntimeError(
                    "La verificacion de registros fallo"
                )

        conexion.commit()

    print("\nETL FINALIZADO CORRECTAMENTE")
    print(
        "Comparador:",
        total_comparador,
        "registros"
    )
    print(
        "Historial ML:",
        total_historial,
        "registros"
    )
    print("Datos guardados en PostgreSQL.")


if __name__ == "__main__":
    main()
