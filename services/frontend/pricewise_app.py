
import os
from datetime import date

import pandas as pd
import requests
import streamlit as st


# ==============================================
# CONFIGURACION
# ==============================================

st.set_page_config(
    page_title="PriceWise AI",
    page_icon="🛒",
    layout="wide"
)

API = os.getenv(
    "PRICEWISE_API_URL",
    "http://localhost:8001"
)

# Referencia de conversion fija, 30/11/2026
TASA_EUR_COP = 3815.20

# Supuesto de inflacion anual usado en la simulacion
INFLACION_ANUAL = 0.04


def convertir(precio_eur):
    return float(precio_eur) * TASA_EUR_COP


def dinero(precio):
    return (
        f"${float(precio):,.0f}"
        .replace(",", ".") + " COP"
    )


def nombre_modelo(modelo):
    return {
        "ultimo_precio": "Precio estable",
        "random_forest": "Análisis de patrones",
        "gradient_boosting": "Análisis avanzado"
    }.get(modelo, modelo)


# ==============================================
# COMUNICACION CON FASTAPI
# ==============================================

@st.cache_data(ttl=300)
def consultar_api(ruta, parametros=None):
    respuesta = requests.get(
        f"{API}{ruta}",
        params=parametros,
        timeout=30
    )
    respuesta.raise_for_status()
    return respuesta.json()


def preparar_datos(registros):
    datos = pd.DataFrame(registros)

    if datos.empty:
        return datos

    datos["product_code"] = (
        datos["product_code"].astype("string")
    )

    datos["location_id"] = pd.to_numeric(
        datos["location_id"],
        errors="coerce"
    )

    datos["price"] = pd.to_numeric(
        datos["price"],
        errors="coerce"
    )

    datos["date"] = pd.to_datetime(
        datos["date"],
        errors="coerce"
    )

    datos = datos.dropna(
        subset=[
            "product_code",
            "location_id",
            "price",
            "date"
        ]
    )

    datos = datos[datos["price"] > 0].copy()

    datos["nombre_producto"] = (
        datos["nombre_producto"]
        .fillna("Producto sin nombre")
        .astype(str)
    )

    datos["nombre_tienda"] = (
        datos["nombre_tienda"]
        .fillna("Establecimiento sin nombre")
        .astype(str)
    )

    datos["precio_cop"] = (
        datos["price"] * TASA_EUR_COP
    )

    return datos


def predecir(precio_anterior, precio_hace_2, modelo):
    respuesta = requests.post(
        f"{API}/predict",
        json={
            "precio_anterior": float(precio_anterior),
            "precio_hace_2": float(precio_hace_2),
            "modelo": modelo
        },
        timeout=15
    )
    respuesta.raise_for_status()

    resultado = respuesta.json()
    return float(resultado["precio_estimado"])


# ==============================================
# ENCABEZADO
# ==============================================

st.title("🛒 PriceWise AI")

st.markdown(
    "### Compara, analiza y estima precios"
)

st.write(
    "Consulta precios reales de diferentes "
    "establecimientos, analiza historiales y "
    "explora estimaciones con Machine Learning."
)

st.caption(
    "Fuente: Open Prices / Open Food Facts. "
    "Los precios originales están en EUR y "
    "se muestran convertidos a COP. "
    "No corresponden necesariamente a precios "
    "actuales en Colombia."
)

try:
    resumen = consultar_api("/datos/resumen")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Productos comparables",
        f"{resumen['productos_comparables']:,}"
    )
    c2.metric(
        "Establecimientos registrados",
        f"{resumen['establecimientos']:,}"
    )
    c3.metric(
        "Observaciones para comparación",
        f"{resumen['registros_comparador']:,}"
    )

except requests.RequestException as error:
    st.error(
        "No se pudo conectar con FastAPI. "
        "Comprueba que el servicio esté funcionando."
    )
    st.code(str(error))
    st.stop()

st.divider()


tab_comparar, tab_analizar = st.tabs([
    "🛒 Comparar precios",
    "🧠 Analizar y predecir"
])


# ==============================================
# PESTAÑA 1: COMPARADOR
# ==============================================

with tab_comparar:

    st.subheader("🔎 Buscar un producto")

    busqueda = st.text_input(
        "Escribe el nombre o código del producto",
        value="Nutella",
        key="busqueda_comparador"
    )

    try:
        resultados = consultar_api(
            "/datos/productos",
            {
                "buscar": busqueda.strip(),
                "limite": 100
            }
        )

    except requests.RequestException as error:
        st.error(f"Error buscando productos: {error}")
        resultados = []

    if not resultados:
        st.info(
            "No se encontraron productos. "
            "Intenta con otra búsqueda."
        )

    else:

        opciones = {
            (
                str(p["nombre_producto"])
                + " | "
                + str(p["product_code"])
                + " | "
                + str(p["establecimientos"])
                + " establecimientos"
            ): p["product_code"]
            for p in resultados
        }

        elegido = st.selectbox(
            "Selecciona el producto exacto",
            list(opciones.keys()),
            key="producto_comparador"
        )

        codigo = opciones[elegido]

        try:
            registros = consultar_api(
                f"/datos/comparador/{codigo}"
            )
            producto = preparar_datos(registros)

        except requests.RequestException as error:
            st.error(f"Error consultando precios: {error}")
            producto = pd.DataFrame()

        if not producto.empty:

            nombre = producto["nombre_producto"].iloc[0]

            st.markdown(f"### 📦 {nombre}")

            st.caption(
                f"Código de producto: {codigo}"
            )

            hoy = pd.Timestamp(date.today())

            producto["antiguedad_dias"] = (
                hoy - producto["date"]
            ).dt.days

            producto = producto.sort_values(
                "precio_cop"
            )

            recientes = (
                (producto["antiguedad_dias"] >= 0)
                & (producto["antiguedad_dias"] <= 90)
            )

            a, b, c = st.columns(3)

            a.metric(
                "Establecimientos",
                producto["location_id"].nunique()
            )

            b.metric(
                "Registros de hasta 90 días",
                int(recientes.sum())
            )

            c.metric(
                "Última observación",
                producto["date"].max().strftime(
                    "%d/%m/%Y"
                )
            )

            st.divider()
            st.subheader("🏪 Comparar establecimientos")

            solo_recientes = st.checkbox(
                "Mostrar únicamente precios "
                "de los últimos 90 días",
                key="recientes_comparador"
            )

            visibles = (
                producto[recientes].copy()
                if solo_recientes
                else producto.copy()
            )

            if visibles.empty:
                st.warning(
                    "No hay precios dentro del período "
                    "seleccionado. Desactiva el filtro "
                    "para ver los registros históricos."
                )

            else:

                visibles["Establecimiento"] = (
                    visibles["nombre_tienda"]
                    + " (ID "
                    + visibles["location_id"]
                    .astype(int).astype(str)
                    + ")"
                )

                visibles["Precio COP"] = (
                    visibles["precio_cop"].map(dinero)
                )

                visibles["Fecha"] = (
                    visibles["date"].dt.strftime(
                        "%d/%m/%Y"
                    )
                )

                tabla = visibles[
                    [
                        "Establecimiento",
                        "Precio COP",
                        "Fecha",
                        "antiguedad_dias"
                    ]
                ].rename(columns={
                    "antiguedad_dias":
                    "Antigüedad (días)"
                })

                st.dataframe(
                    tabla,
                    hide_index=True,
                    use_container_width=True
                )

                st.subheader("📊 Comparación visual")

                grafica = (
                    visibles.head(15)
                    .set_index("Establecimiento")
                    ["precio_cop"]
                )

                st.bar_chart(
                    grafica,
                    horizontal=True,
                    x_label="Precio convertido a COP",
                    y_label="Establecimiento"
                )

                if (
                    visibles["date"].max()
                    - visibles["date"].min()
                ).days > 30:
                    st.warning(
                        "Los precios de las tiendas "
                        "corresponden a fechas separadas "
                        "por más de 30 días."
                    )

                if (
                    visibles["antiguedad_dias"] > 90
                ).any():
                    st.warning(
                        "Algunos precios son antiguos. "
                        "Estos registros no representan "
                        "ofertas vigentes verificadas."
                    )

                st.caption(
                    "La tabla presenta el último precio "
                    "registrado por establecimiento, "
                    "ordenado de menor a mayor."
                )

                descarga = visibles[
                    [
                        "product_code",
                        "nombre_producto",
                        "nombre_tienda",
                        "location_id",
                        "price",
                        "precio_cop",
                        "date"
                    ]
                ].to_csv(index=False).encode(
                    "utf-8-sig"
                )

                st.download_button(
                    "📥 Descargar comparación",
                    data=descarga,
                    file_name="pricewise_comparacion.csv",
                    mime="text/csv"
                )

            # ==================================
            # ESCENARIO FUTURO CON INFLACION
            # ==================================

            st.divider()
            st.subheader(
                "📅 ¿Cuánto podría costar en el futuro?"
            )

            st.write(
                "Consulta un escenario orientativo "
                "considerando los precios de varios "
                "establecimientos y un supuesto "
                "de inflación anual."
            )

            meses = st.select_slider(
                "Plazo de proyección",
                options=[1, 3, 6, 12],
                value=3,
                format_func=lambda m: f"{m} meses",
                key="meses_comparador"
            )

            referencia_eur = float(
                producto["price"].median()
            )

            factor = (
                1 + INFLACION_ANUAL
            ) ** (meses / 12)

            proyectado_eur = (
                referencia_eur * factor
            )

            porcentaje = (factor - 1) * 100

            p1, p2 = st.columns(2)

            p1.metric(
                "Referencia histórica entre tiendas",
                dinero(convertir(referencia_eur))
            )

            p2.metric(
                f"Escenario a {meses} meses",
                dinero(convertir(proyectado_eur)),
                delta=f"+{porcentaje:.2f}%",
                delta_color="off"
            )

            st.caption(
                "Escenario matemático con una tasa "
                "anual configurada del 4 %. "
                "La referencia es la mediana de los "
                "últimos precios históricos por tienda. "
                "No representa una cotización actual, "
                "ni una predicción validada a plazo fijo."
            )

            # ==================================
            # ESTIMACION GENERAL CON ML
            # ==================================

            st.divider()
            st.subheader(
                "🧠 Estimación general entre tiendas"
            )

            st.write(
                "Cuando existen historiales suficientes, "
                "el sistema estima el siguiente precio "
                "observado para cada establecimiento "
                "y combina las estimaciones."
            )

            try:
                datos_historial = preparar_datos(
                    consultar_api(
                        f"/datos/historial/{codigo}"
                    )
                )
            except requests.RequestException as error:
                st.error(
                    f"No se pudo consultar el historial: {error}"
                )
                datos_historial = pd.DataFrame()

            series = []

            if not datos_historial.empty:

                for id_tienda, grupo in (
                    datos_historial
                    .sort_values("date")
                    .groupby("location_id")
                ):

                    if len(grupo) >= 2:
                        series.append({
                            "tienda": grupo[
                                "nombre_tienda"
                            ].iloc[-1],
                            "anterior": float(
                                grupo["price"].iloc[-1]
                            ),
                            "hace_2": float(
                                grupo["price"].iloc[-2]
                            )
                        })

            st.caption(
                "Establecimientos con historial "
                f"disponible para ML: {len(series)}"
            )

            if series:

                modelo_general = st.selectbox(
                    "Método de estimación general",
                    [
                        "ultimo_precio",
                        "random_forest",
                        "gradient_boosting"
                    ],
                    format_func=nombre_modelo,
                    key="modelo_general"
                )

                if st.button(
                    "🔮 Calcular estimación general",
                    key="boton_general",
                    use_container_width=True
                ):

                    predicciones = []
                    fallos = 0

                    with st.spinner(
                        "Calculando estimaciones..."
                    ):

                        for serie in series:
                            try:
                                estimado = predecir(
                                    serie["anterior"],
                                    serie["hace_2"],
                                    modelo_general
                                )

                                if estimado > 0:
                                    predicciones.append(
                                        estimado
                                    )
                                else:
                                    fallos += 1

                            except (
                                requests.RequestException,
                                KeyError,
                                ValueError,
                                TypeError
                            ):
                                fallos += 1

                    if predicciones:

                        mediana_ml = float(
                            pd.Series(
                                predicciones
                            ).median()
                        )

                        st.metric(
                            "Próximo precio observado "
                            "estimado entre tiendas",
                            dinero(convertir(mediana_ml))
                        )

                        st.success(
                            "Resultado basado en "
                            f"{len(predicciones)} "
                            "establecimiento(s)."
                        )

                        if fallos:
                            st.warning(
                                f"No se pudieron calcular "
                                f"{fallos} estimaciones."
                            )

                        st.caption(
                            "Se utiliza la mediana de "
                            "las predicciones por tienda. "
                            "No equivale a una predicción "
                            "para una fecha futura exacta."
                        )

                    else:
                        st.error(
                            "No se pudieron obtener "
                            "predicciones desde la API."
                        )

            else:
                st.info(
                    "Este producto tiene precios para "
                    "comparar, pero no suficientes "
                    "historiales en el conjunto ML. "
                    "Puedes consultar el escenario "
                    "de inflación anterior."
                )


# ==============================================
# PESTAÑA 2: ANALIZAR Y PREDECIR
# ==============================================

with tab_analizar:

    st.subheader("📈 Analizar historial de precios")

    buscar_ml = st.text_input(
        "Buscar producto para analizar",
        value="Nutella",
        key="buscar_ml"
    )

    try:
        productos_ml = consultar_api(
            "/datos/productos-ml",
            {
                "buscar": buscar_ml.strip(),
                "limite": 100
            }
        )
    except requests.RequestException as error:
        st.error(f"Error consultando productos: {error}")
        productos_ml = []

    if not productos_ml:
        st.info(
            "No hay productos con historial "
            "para esta búsqueda."
        )

    else:

        opciones_ml = {
            (
                str(p["nombre_producto"])
                + " | "
                + str(p["product_code"])
            ): p["product_code"]
            for p in productos_ml
        }

        elegido_ml = st.selectbox(
            "Producto para analizar",
            list(opciones_ml.keys()),
            key="producto_ml"
        )

        codigo_ml = opciones_ml[elegido_ml]

        try:
            historial_total = preparar_datos(
                consultar_api(
                    f"/datos/historial/{codigo_ml}"
                )
            )
        except requests.RequestException as error:
            st.error(
                f"Error consultando historial: {error}"
            )
            historial_total = pd.DataFrame()

        if not historial_total.empty:

            tiendas = (
                historial_total[
                    ["location_id", "nombre_tienda"]
                ]
                .drop_duplicates(
                    subset=["location_id"]
                )
                .sort_values("nombre_tienda")
            )

            opciones_tienda = {
                (
                    str(fila.nombre_tienda)
                    + " (ID "
                    + str(int(fila.location_id))
                    + ")"
                ): fila.location_id
                for fila in tiendas.itertuples()
            }

            tienda_elegida = st.selectbox(
                "Establecimiento",
                list(opciones_tienda.keys()),
                key="tienda_ml"
            )

            id_tienda = (
                opciones_tienda[tienda_elegida]
            )

            historial = historial_total[
                historial_total["location_id"]
                == id_tienda
            ].sort_values("date").copy()

            st.markdown(
                "### 📦 "
                + historial["nombre_producto"].iloc[0]
            )

            h1, h2, h3 = st.columns(3)

            h1.metric(
                "Último precio registrado",
                dinero(
                    historial["precio_cop"].iloc[-1]
                )
            )

            h2.metric(
                "Observaciones",
                len(historial)
            )

            h3.metric(
                "Última observación",
                historial["date"].iloc[-1]
                .strftime("%d/%m/%Y")
            )

            st.subheader("📉 Evolución del precio")

            st.line_chart(
                historial.set_index("date")[
                    "precio_cop"
                ],
                x_label="Fecha",
                y_label="Precio convertido a COP"
            )

            with st.expander(
                "📋 Consultar historial detallado"
            ):

                tabla_historial = historial[
                    ["date", "price", "precio_cop"]
                ].rename(columns={
                    "date": "Fecha",
                    "price": "Precio EUR",
                    "precio_cop": "Precio COP"
                })

                st.dataframe(
                    tabla_historial,
                    use_container_width=True,
                    hide_index=True
                )

            st.divider()
            st.subheader(
                "🧠 Estimar el siguiente precio observado"
            )

            metodo = st.radio(
                "¿Cómo quieres analizar el precio?",
                [
                    "ultimo_precio",
                    "random_forest",
                    "gradient_boosting"
                ],
                format_func=nombre_modelo,
                key="metodo_ml"
            )

            explicaciones = {
                "ultimo_precio": (
                    "Utiliza el último precio conocido "
                    "como referencia."
                ),
                "random_forest": (
                    "Analiza patrones aprendidos "
                    "mediante múltiples árboles."
                ),
                "gradient_boosting": (
                    "Utiliza árboles entrenados "
                    "para corregir errores previos."
                )
            }

            st.info(explicaciones[metodo])

            if len(historial) < 2:
                st.warning(
                    "No hay suficientes observaciones."
                )

            elif st.button(
                "🔮 Estimar precio",
                type="primary",
                use_container_width=True,
                key="boton_ml"
            ):

                anterior = float(
                    historial["price"].iloc[-1]
                )

                hace_2 = float(
                    historial["price"].iloc[-2]
                )

                try:
                    estimado = predecir(
                        anterior, hace_2, metodo
                    )

                    variacion = (
                        (estimado - anterior)
                        / anterior * 100
                    )

                    st.success(
                        "Estimación calculada correctamente"
                    )

                    r1, r2 = st.columns(2)

                    r1.metric(
                        "Último precio",
                        dinero(convertir(anterior))
                    )

                    r2.metric(
                        "Precio estimado",
                        dinero(convertir(estimado)),
                        delta=f"{variacion:+.2f}%",
                        delta_color="inverse"
                    )

                    st.caption(
                        "La estimación se refiere "
                        "al siguiente precio observado, "
                        "no a un día específico. "
                        "No garantiza un precio futuro."
                    )

                except (
                    requests.RequestException,
                    KeyError,
                    ValueError,
                    TypeError
                ) as error:
                    st.error(
                        "No fue posible calcular "
                        "la estimación."
                    )
                    st.code(str(error))


# ==============================================
# INFORMACION FINAL
# ==============================================

st.divider()

st.subheader("ℹ️ Sobre PriceWise AI")

st.write(
    "Prototipo académico de comparación y análisis "
    "de precios desarrollado con Python, "
    "PostgreSQL, FastAPI, Streamlit y Machine Learning."
)

st.caption(
    "Datos: Open Prices / Open Food Facts. "
    "Conversión fija de referencia: "
    "3.815,20 COP por EUR (30/11/2026). "
    "Inflación utilizada en el escenario: "
    "4 % anual como supuesto configurable. "
    "Mercado Libre, Temu y SHEIN son "
    "integraciones futuras, no activas."
)
