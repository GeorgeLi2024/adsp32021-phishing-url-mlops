# Evidently monitoring dashboard. The version matches the one that writes the snapshots.
FROM python:3.12-slim
RUN pip install --no-cache-dir evidently==0.7.23
EXPOSE 8001
