
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Conservar la estructura de carpetas del proyecto
# para que Streamlit encuentre los datos.
COPY pricewise_app.py /app/services/frontend/pricewise_app.py

RUN useradd --create-home app
USER app

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", \
     "/app/services/frontend/pricewise_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
