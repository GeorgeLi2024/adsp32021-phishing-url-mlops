# MLflow tracking server and model registry (Postgres backend store).
FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.18.0 psycopg2-binary==2.9.13
EXPOSE 5000
