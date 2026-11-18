# Apache Airflow 3.4.0 with the pipeline's own Python environment.
#
# Airflow pins its dependencies with a constraint file (pandas 3, pyarrow 25, ...), which
# conflicts with the versions the models are trained with. So the pipeline packages live in
# a second virtual environment, /opt/ml-venv, and every Airflow task runs one pipeline step
# in it (`python -m phishing.steps <step>`). Airflow itself stays exactly as shipped.
FROM apache/airflow:3.4.0-python3.12

USER root
# LightGBM and XGBoost need the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean
COPY requirements.txt /tmp/ml-requirements.txt
RUN python -m venv /opt/ml-venv \
    && /opt/ml-venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/ml-venv/bin/pip install --no-cache-dir -r /tmp/ml-requirements.txt

USER airflow
