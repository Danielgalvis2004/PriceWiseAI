
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error

RUTA = Path("datalake/processed/datos_ml.csv")

df = pd.read_csv(RUTA)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").dropna(
    subset=[
        "precio_anterior",
        "precio_hace_2",
        "price"
    ]
)

# Solo variables disponibles antes de la observacion.
columnas = [
    "precio_anterior",
    "precio_hace_2"
]

fechas = df["date"].sort_values().unique()

# Tres puntos de corte temporales.
cortes = [
    fechas[int(len(fechas) * proporcion)]
    for proporcion in (0.55, 0.70, 0.85)
]

resultados = []

for i, corte in enumerate(cortes, start=1):
    train = df[df["date"] < corte]
    test = df[df["date"] >= corte].copy()

    if len(train) == 0 or len(test) == 0:
        continue

    X_train = train[columnas]
    y_train = train["price"]
    X_test = test[columnas]
    y_test = test["price"]

    modelos = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=20,
            random_state=42
        )
    }

    mae_base = mean_absolute_error(
        y_test, test["precio_anterior"]
    )

    resultados.append({
        "fold": i,
        "modelo": "Ultimo precio",
        "MAE": mae_base
    })

    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        pred = modelo.predict(X_test)

        resultados.append({
            "fold": i,
            "modelo": nombre,
            "MAE": mean_absolute_error(y_test, pred)
        })

tabla = pd.DataFrame(resultados)

print("\nVALIDACION TEMPORAL")
print(tabla.pivot(
    index="fold",
    columns="modelo",
    values="MAE"
).round(4))

print("\nMAE PROMEDIO")
print(
    tabla.groupby("modelo")["MAE"]
    .mean()
    .sort_values()
    .round(4)
)

salida = Path("datalake/processed/validacion_modelos.csv")
tabla.to_csv(salida, index=False)

print("\nResultados guardados:", salida)
