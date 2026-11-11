# Serving image: the champion model from the MLflow registry behind a FastAPI app.
# Build after `python pipeline.py`, which exports the model to serving/model/.
FROM python:3.12-slim

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# features.py is copied so any registered candidate can be loaded (the format-rules
# baseline calls it); app.py is the service; model/ holds the exported champion.
COPY phishing/__init__.py phishing/features.py phishing/
COPY serving/app.py .
COPY serving/model/ model/

ENV MODEL_DIR=/app/model \
    PREDICTION_LOG=/app/logs/predictions.jsonl \
    PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
