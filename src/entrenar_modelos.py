
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

RUTA = Path("datalake/processed/datos_ml.csv")
CARPETA = Path("models")
CARPETA.mkdir(exist_ok=True)

df = pd.read_csv(RUTA)
df["date"] = pd.to_datetime(df["date"])

# Solo usamos datos históricos conocidos.
VARIABLES = [
    "precio_anterior",
    "precio_hace_2"
]

df = df.dropna(
    subset=VARIABLES + ["price", "date"]
).sort_values("date")

# División cronológica, sin mezclar fechas.
fechas = np.sort(df["date"].unique())
corte = fechas[int(len(fechas) * 0.8)]

train = df[df["date"] < corte]
test = df[df["date"] >= corte]

X_train = train[VARIABLES]
y_train = train["price"]

X_test = test[VARIABLES]
y_test = test["price"]

modelos = {
    "random_forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),
    "gradient_boosting": HistGradientBoostingRegressor(
        max_iter=150,
        max_leaf_nodes=20,
        random_state=42
    )
}

resultados = []

def evaluar(nombre, pred):
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    resultados.append({
        "modelo": nombre,
        "MAE": round(float(mae), 6),
        "RMSE": round(float(rmse), 6)
    })

# Referencia: último precio conocido
evaluar("ultimo_precio", X_test["precio_anterior"])

# Entrenar y guardar modelos de ML
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)

    evaluar(nombre, predicciones)

    joblib.dump(
        modelo,
        CARPETA / f"{nombre}.joblib"
    )

# Guardar configuración reproducible
configuracion = {
    "variables": VARIABLES,
    "fecha_corte": str(pd.Timestamp(corte).date()),
    "registros_entrenamiento": len(train),
    "registros_prueba": len(test),
    "moneda": "EUR",
    "objetivo": "siguiente_precio_observado",
    "version": "1.0"
}

with open(
    CARPETA / "configuracion.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(
        configuracion,
        archivo,
        indent=4,
        ensure_ascii=False
    )

tabla = pd.DataFrame(resultados)
tabla = tabla.sort_values("MAE")

tabla.to_csv(
    "datalake/processed/metricas_modelos.csv",
    index=False
)

print("\nRESULTADOS FINALES:")
print(tabla.to_string(index=False))

print("\nMejor metodo:", tabla.iloc[0]["modelo"])
print("Modelos guardados correctamente.")
print("Configuracion guardada.")
