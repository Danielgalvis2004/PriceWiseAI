
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY pricewise_api.py .

RUN useradd --create-home app

USER app

EXPOSE 8000

CMD ["uvicorn", "pricewise_api:app", \
     "--host", "0.0.0.0", "--port", "8000"]
