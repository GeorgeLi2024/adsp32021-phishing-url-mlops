-- Runs once when the Postgres volume is created. The `airflow` database is created by the
-- POSTGRES_DB setting; this adds the one MLflow uses as its backend store.
CREATE DATABASE mlflow;
