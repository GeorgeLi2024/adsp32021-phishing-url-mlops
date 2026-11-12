# Evidently monitoring dashboard. The version matches the one that writes the snapshots.
# pandas and numpy are pinned like requirements.txt: evidently 0.7.23 does not import with pandas 3.
FROM python:3.12-slim
RUN pip install --no-cache-dir evidently==0.7.23 pandas==2.3.3 numpy==2.5.4
EXPOSE 8001
