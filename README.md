
# 🛒 PriceWise AI

### Sistema inteligente de comparación y estimación de precios

**Proyecto final — Diplomado de Análisis de Datos y Machine Learning en Python, Ruta Avanzada**  
Universidad de Antioquia

PriceWise AI es un prototipo académico que permite comparar precios históricos de productos entre establecimientos, analizar su evolución y estimar el siguiente precio observado mediante Machine Learning.

El sistema integra PostgreSQL, FastAPI, Streamlit y Docker Compose.

## 1. Funcionalidades

### Comparación de precios

- Búsqueda por nombre o código de producto.
- Comparación del mismo producto entre establecimientos.
- Visualización de precios y fechas de observación.
- Ordenamiento de precios de menor a mayor.
- Filtro de registros observados en los últimos 90 días.
- Gráficas comparativas.
- Exportación de resultados a CSV.

### Análisis y predicción

- Consulta de historiales de precios.
- Visualización de la evolución temporal.
- Estimación del siguiente precio observado.
- Comparación de tres métodos:
  - Precio estable: último precio conocido.
  - Análisis de patrones: Random Forest.
  - Análisis avanzado: Gradient Boosting.
- Estimación general combinando resultados de establecimientos con historial suficiente.

### Escenarios de inflación

La aplicación permite calcular escenarios orientativos a 1, 3, 6 y 12 meses.

Se utiliza una tasa anual fija del 4 % como supuesto configurable de demostración.

Estos escenarios son independientes de los modelos de Machine Learning y no representan predicciones validadas para una fecha futura determinada.

## 2. Fuente de datos

Los datos proceden de **Open Prices**, iniciativa de Open Food Facts.

Fuente pública:
https://huggingface.co/datasets/openfoodfacts/open-prices

El conjunto original descargado contenía 347.157 observaciones.

Se prepararon dos conjuntos principales:

| Conjunto | Registros | Uso |
|---|---:|---|
| Comparador | 118.096 | Comparación entre establecimientos |
| Historial ML | 12.325 | Análisis y entrenamiento predictivo |

El comparador contiene:

- 31.529 productos comparables.
- 2.795 establecimientos distintos.

Los datos son observaciones históricas reales, principalmente de establecimientos europeos.

**Los precios no provienen de Mercado Libre, Temu ni SHEIN.** La integración con estas plataformas queda planteada como trabajo futuro.

### Moneda

Los modelos utilizan precios originales en EUR.

La interfaz presenta una conversión orientativa a pesos colombianos mediante una tasa fija de referencia de:

**1 EUR = 3.815,20 COP**

La tasa utilizada corresponde a la referencia configurada para el 30 de noviembre de 2026.

No se emplean tasas de cambio históricas para cada observación. Por tanto, los valores convertidos no representan precios comerciales actuales en Colombia.

## 3. Arquitectura

El sistema se organiza en cuatro servicios:

```text
                 USUARIO
                    |
                    v
              STREAMLIT
                Puerto 8503
                    |
                    v
                 FASTAPI
                Puerto 8000
                /       \
               v         v
          POSTGRESQL   MODELOS ML
          Puerto 5433  Random Forest
                      Gradient Boosting
               ^
               |
              ETL
               |
               v
        ARCHIVOS PROCESADOS
```

### Componentes

**PostgreSQL**

Almacena los datos utilizados por el comparador y los historiales de precios.

**ETL**

Lee los archivos procesados, valida su contenido y carga los registros en PostgreSQL. La carga es transaccional y se puede repetir.

**FastAPI**

Proporciona endpoints para consultar productos, establecimientos, historiales y realizar predicciones.

**Streamlit**

Ofrece la interfaz del usuario. Consulta los datos a través de FastAPI, sin acceder directamente a PostgreSQL.

**Docker Compose**

Orquesta los cuatro servicios y sus dependencias.

## 4. Tecnologías

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Joblib
- FastAPI
- Streamlit
- PostgreSQL 16
- Psycopg
- Docker y Docker Compose
- Pytest

## 5. Instalación y ejecución

### Requisitos

- Docker Desktop instalado y funcionando.
- Docker Compose disponible.
- Git, si se desea clonar el repositorio.

### Paso 1. Obtener el proyecto

Clonar el repositorio desde GitHub o descargar su contenido.

Ubicarse en la carpeta principal `PriceWiseAI`.

### Paso 2. Configurar las variables de entorno

En Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Editar `.env` y establecer una contraseña segura para PostgreSQL.

El archivo `.env` no debe publicarse.

### Paso 3. Iniciar la aplicación

```powershell
docker compose up --build -d
```

Docker iniciará PostgreSQL, ejecutará el ETL, levantará FastAPI y finalmente iniciará Streamlit.

### Paso 4. Abrir la interfaz

**Aplicación:**

http://localhost:8503

**Documentación de FastAPI:**

http://localhost:8000/docs

**Estado de FastAPI:**

http://localhost:8000/health

### Consultar el estado de los contenedores

```powershell
docker compose ps -a
```

El ETL debe finalizar con código 0. PostgreSQL y FastAPI deben permanecer saludables, y Streamlit debe mantenerse en ejecución.

### Detener los servicios

```powershell
docker compose down
```

Este comando conserva los datos persistentes de PostgreSQL.

No usar `docker compose down -v` si se desea conservar el volumen de la base de datos.

### Puertos

La configuración actual publica:

| Servicio | Puerto |
|---|---|
| Streamlit | 8503 |
| FastAPI | 8000 |
| PostgreSQL | 5433 |

Estos puertos pueden requerir ajustes si otros programas los están utilizando.

## 6. API

### Estado del servicio

`GET /health`

Devuelve el estado de la API y los modelos cargados.

### Resumen de datos

`GET /datos/resumen`

Devuelve las cantidades de registros, productos y establecimientos.

### Buscar productos

`GET /datos/productos?buscar=Nutella&limite=5`

Busca productos por nombre o código.

### Comparar establecimientos

`GET /datos/comparador/{codigo}`

Devuelve los últimos precios históricos disponibles por establecimiento para el código indicado.

### Consultar historial

`GET /datos/historial/{codigo}`

Devuelve los registros históricos disponibles del producto.

### Productos con historial para ML

`GET /datos/productos-ml`

Permite buscar productos disponibles para análisis predictivo.

### Realizar una predicción

`POST /predict`

Ejemplo de solicitud:

```json
{
  "precio_anterior": 3.50,
  "precio_hace_2": 3.80,
  "modelo": "random_forest"
}
```

Ejemplo de respuesta:

```json
{
  "modelo": "random_forest",
  "precio_estimado": 3.62,
  "moneda": "EUR",
  "objetivo": "siguiente_precio_observado"
}
```

Los modelos aceptados son:

- `ultimo_precio`
- `random_forest`
- `gradient_boosting`

## 7. Modelos de Machine Learning

Se entrenaron dos algoritmos supervisados de regresión:

**Random Forest Regressor**

Combina las predicciones de múltiples árboles de decisión.

**HistGradientBoostingRegressor**

Construye modelos de manera secuencial para corregir errores de predicción.

Ambos reciben dos variables:

- `precio_anterior`
- `precio_hace_2`

Su objetivo es estimar el siguiente precio observado.

### Evaluación

Se utilizó una separación temporal de los datos para comparar los modelos con un método de referencia.

Resultados obtenidos:

| Método | MAE (EUR) | RMSE (EUR) |
|---|---:|---:|
| Último precio | 0.055421 | 0.428311 |
| Random Forest | 0.131336 | 0.611810 |
| Gradient Boosting | 0.132701 | 0.644236 |

El método basado en el último precio presentó el menor error en esta evaluación.

Random Forest obtuvo resultados ligeramente mejores que Gradient Boosting, pero ninguno superó la referencia simple.

Esto demuestra que una mayor complejidad del modelo no garantiza mejores predicciones.

Los resultados reflejan el conjunto y el procedimiento de evaluación utilizados; no deben interpretarse como garantías sobre precios futuros.

## 8. Pruebas automáticas

El proyecto incluye pruebas de la API mediante Pytest.

Para ejecutarlas desde el entorno Python local, instalar las dependencias de prueba y ejecutar:

```powershell
python -m pytest services/api/tests -v
```

En la verificación realizada durante el desarrollo:

**11 pruebas aprobadas, 0 fallidas.**

Se comprueban:

- Estado de FastAPI.
- Predicción mediante último precio.
- Predicción mediante los dos modelos de ML.
- Rechazo de entradas inválidas.
- Manejo de modelos inexistentes.
- Consulta de productos.
- Consulta del resumen de datos.

Las pruebas unitarias utilizan modelos temporales y respuestas simuladas para algunas consultas. Además, se verificó manualmente el funcionamiento integrado de Docker, FastAPI y PostgreSQL.

## 9. Estructura del repositorio

```text
PriceWiseAI/
|
|-- datalake/
|   |-- raw/
|   |-- processed/
|       |-- comparador.csv
|       |-- datos_ml.csv
|       |-- datos_ml_completos.csv
|       |-- metricas_modelos.csv
|       |-- series_utiles.csv
|       |-- validacion_modelos.csv
|
|-- models/
|   |-- random_forest.joblib
|   |-- gradient_boosting.joblib
|   |-- configuracion.json
|
|-- services/
|   |-- api/
|   |   |-- pricewise_api.py
|   |   |-- Dockerfile
|   |   |-- requirements.txt
|   |   |-- tests/
|   |
|   |-- etl/
|   |   |-- pricewise_etl.py
|   |   |-- Dockerfile
|   |   |-- requirements.txt
|   |
|   |-- frontend/
|       |-- pricewise_app.py
|       |-- Dockerfile
|       |-- requirements.txt
|
|-- src/
|   |-- seleccionar_productos_ml.py
|   |-- preparar_datos_ml.py
|   |-- agregar_nombres.py
|   |-- preparar_comparador.py
|   |-- entrenar_modelos.py
|   |-- validar_modelos.py
|
|-- docker-compose.yml
|-- .env.example
|-- .gitignore
|-- README.md
```

## 10. Reproducibilidad de los datos

El repositorio incluye los archivos procesados y los modelos necesarios para ejecutar la aplicación mediante Docker Compose.

El archivo original `prices.parquet` no se incluye en Git debido a su tamaño.

Para reproducir la preparación de datos y el entrenamiento desde la fuente original, es necesario obtener una versión compatible del conjunto Open Prices y colocarla en:

`datalake/raw/prices.parquet`

Los scripts de preparación y entrenamiento se encuentran en `src/`.

Los resultados pueden variar si se utiliza una versión posterior del dataset o un entorno de dependencias diferente.

La ejecución de la aplicación con los datos procesados incluidos no requiere descargar nuevamente el dataset original.

## 11. Limitaciones

- Las observaciones históricas pueden tener fechas diferentes.
- El menor precio registrado no necesariamente es el menor precio disponible actualmente.
- La cobertura de productos y establecimientos es desigual.
- Los modelos utilizan únicamente dos precios anteriores.
- Las predicciones no están asociadas a una fecha futura exacta.
- La selección de series y la disponibilidad irregular de datos limitan la generalización de la evaluación.
- Las proyecciones por inflación suponen una tasa fija y son independientes del modelo ML.
- La conversión EUR/COP es orientativa.
- La aplicación no realiza scraping activo de tiendas comerciales.
- No se validaron recomendaciones de compra en condiciones reales.

## 12. Trabajo futuro

Se consideran las siguientes mejoras:

- Integración autorizada con plataformas comerciales.
- Actualización periódica y automática de observaciones.
- Incorporación de variables temporales, tienda, categoría y características de producto.
- Modelos específicos para distintos horizontes de predicción.
- Evaluaciones temporales adicionales y comparación con métodos más simples.
- Actualización de tasas de cambio e indicadores económicos mediante fuentes oficiales.
- Mayor cobertura de productos en Colombia.
- Despliegue en infraestructura accesible públicamente.

## 13. Alcance académico

PriceWise AI fue desarrollado como proyecto académico para demostrar un flujo integrado de ingeniería de datos, almacenamiento, aprendizaje automático, servicios web, visualización y contenedorización.

Los precios, análisis y estimaciones se presentan con fines educativos y exploratorios. No constituyen cotizaciones comerciales ni garantías sobre valores futuros.

**Universidad de Antioquia — Diplomado de Análisis de Datos y Machine Learning en Python.**
