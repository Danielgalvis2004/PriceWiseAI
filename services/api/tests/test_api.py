
"""
Pruebas automáticas de PriceWise AI.

Ejecutar desde la raíz del proyecto:

python -m pytest services/api/tests -v

Las pruebas utilizan modelos temporales y
consultas simuladas a PostgreSQL.
No modifican la base de datos real.
"""

import importlib
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor


# Permitir importar pricewise_api.py
CARPETA_API = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARPETA_API))


@pytest.fixture()
def entorno_api(tmp_path, monkeypatch):
    """
    Crea modelos de prueba y una API temporal.
    """

    X = pd.DataFrame({
        "precio_anterior": [2.0, 3.0, 4.0, 5.0],
        "precio_hace_2": [2.5, 3.5, 4.5, 5.5]
    })

    y = [2.2, 3.2, 4.2, 5.2]

    modelo_rf = DummyRegressor(
        strategy="mean"
    ).fit(X, y)

    modelo_gb = DummyRegressor(
        strategy="median"
    ).fit(X, y)

    joblib.dump(
        modelo_rf,
        tmp_path / "random_forest.joblib"
    )

    joblib.dump(
        modelo_gb,
        tmp_path / "gradient_boosting.joblib"
    )

    monkeypatch.setenv(
        "MODELS_DIR",
        str(tmp_path)
    )

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://test:test@localhost:5432/test"
    )

    import pricewise_api

    importlib.reload(pricewise_api)

    with TestClient(pricewise_api.app) as cliente:
        yield cliente, pricewise_api


# ============================================
# 1. ESTADO DE FASTAPI
# ============================================

def test_health(entorno_api):
    cliente, _ = entorno_api

    respuesta = cliente.get("/health")

    assert respuesta.status_code == 200

    datos = respuesta.json()

    assert datos["status"] == "ok"

    assert "random_forest" in datos["modelos_cargados"]
    assert "gradient_boosting" in datos["modelos_cargados"]


# ============================================
# 2. PRECIO ESTABLE
# ============================================

def test_precio_estable(entorno_api):
    cliente, _ = entorno_api

    respuesta = cliente.post(
        "/predict",
        json={
            "precio_anterior": 3.50,
            "precio_hace_2": 3.80,
            "modelo": "ultimo_precio"
        }
    )

    assert respuesta.status_code == 200

    resultado = respuesta.json()

    assert resultado["precio_estimado"] == 3.50
    assert resultado["moneda"] == "EUR"


# ============================================
# 3. RANDOM FOREST
# ============================================

def test_random_forest(entorno_api):
    cliente, _ = entorno_api

    respuesta = cliente.post(
        "/predict",
        json={
            "precio_anterior": 3.50,
            "precio_hace_2": 3.80,
            "modelo": "random_forest"
        }
    )

    assert respuesta.status_code == 200

    resultado = respuesta.json()

    assert resultado["modelo"] == "random_forest"
    assert resultado["precio_estimado"] > 0


# ============================================
# 4. GRADIENT BOOSTING
# ============================================

def test_gradient_boosting(entorno_api):
    cliente, _ = entorno_api

    respuesta = cliente.post(
        "/predict",
        json={
            "precio_anterior": 3.50,
            "precio_hace_2": 3.80,
            "modelo": "gradient_boosting"
        }
    )

    assert respuesta.status_code == 200

    resultado = respuesta.json()

    assert resultado["modelo"] == "gradient_boosting"
    assert resultado["precio_estimado"] > 0


# ============================================
# 5. ENTRADAS INVALIDAS
# ============================================

@pytest.mark.parametrize(
    "datos",
    [
        {
            "precio_anterior": -2,
            "precio_hace_2": 3,
            "modelo": "ultimo_precio"
        },
        {
            "precio_anterior": 3,
            "precio_hace_2": 0,
            "modelo": "random_forest"
        },
        {
            "precio_anterior": 3,
            "modelo": "gradient_boosting"
        },
        {
            "precio_anterior": "abc",
            "precio_hace_2": 3,
            "modelo": "random_forest"
        }
    ]
)
def test_entradas_invalidas(entorno_api, datos):
    cliente, _ = entorno_api

    respuesta = cliente.post(
        "/predict",
        json=datos
    )

    assert respuesta.status_code == 422


# ============================================
# 6. MODELO DESCONOCIDO
# ============================================

def test_modelo_desconocido(entorno_api):
    cliente, _ = entorno_api

    respuesta = cliente.post(
        "/predict",
        json={
            "precio_anterior": 3.50,
            "precio_hace_2": 3.80,
            "modelo": "modelo_inexistente"
        }
    )

    assert respuesta.status_code == 400


# ============================================
# 7. CONSULTA DE PRODUCTOS
# ============================================

def test_buscar_productos(entorno_api, monkeypatch):
    cliente, api = entorno_api

    def consulta_simulada(sql, parametros=()):
        return [
            {
                "product_code": "3017620422003",
                "nombre_producto": "Nutella 400g",
                "establecimientos": 103
            }
        ]

    monkeypatch.setattr(
        api,
        "consultar",
        consulta_simulada
    )

    respuesta = cliente.get(
        "/datos/productos",
        params={
            "buscar": "Nutella",
            "limite": 5
        }
    )

    assert respuesta.status_code == 200

    productos = respuesta.json()

    assert len(productos) == 1

    assert productos[0]["product_code"] == (
        "3017620422003"
    )


# ============================================
# 8. RESUMEN DE POSTGRESQL
# ============================================

def test_resumen_datos(entorno_api, monkeypatch):
    cliente, api = entorno_api

    def consulta_simulada(sql, parametros=()):
        return [{
            "registros_comparador": 118096,
            "productos_comparables": 31529,
            "establecimientos": 2795,
            "registros_historial": 12325
        }]

    monkeypatch.setattr(
        api,
        "consultar",
        consulta_simulada
    )

    respuesta = cliente.get("/datos/resumen")

    assert respuesta.status_code == 200

    datos = respuesta.json()

    assert datos["registros_comparador"] == 118096
    assert datos["registros_historial"] == 12325
