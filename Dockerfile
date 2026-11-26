# Serving image: the champion model from the MLflow registry behind a FastAPI app.
# Build it after the training DAG has exported the model to serving/model/ (scripts/run_all.sh
# does this); the image tag is the model's semantic version.
FROM python:3.12-slim

WORKDIR /app

# LightGBM needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean

# Dependencies first, so code changes do not reinstall them.
COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# features.py is copied because the saved pipeline refers to its functions by name
# (normalize_urls, format_flags); app.py is the service; model/ holds the exported champion.
COPY phishing/__init__.py phishing/features.py phishing/traffic.py phishing/
COPY serving/app.py .
COPY serving/model/ model/

ENV MODEL_DIR=/app/model \
    PREDICTION_LOG=/app/logs/predictions.jsonl \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
