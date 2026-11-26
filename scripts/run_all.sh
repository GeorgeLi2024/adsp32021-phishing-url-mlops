#!/usr/bin/env bash
# Run the whole pipeline: the same script runs in GitHub Actions and on a laptop.
#
#   1. build the images and start Postgres, MLflow and Airflow
#   2. run the training DAG (data versions, AutoML, registry, export of the champion)
#   3. build and start the API container and the Evidently dashboard
#   4. unpause the scheduled monitoring DAG and require a fresh successful scheduled run
#   5. test the running API (after the gate, because the tests send refused inputs on purpose)
#   6. run the production validation DAG (clean batch, four corrupted batches, alerts)
#   7. export the MLflow tracking data
#   8. check that the monitoring found nothing in the clean batch and something in every
#      corrupted one; the script's exit status is that check's
#
# The stack is left running so its web pages can be opened (see README). Stop it with
# `docker compose --profile serve down -v` or reset everything with scripts/clean.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==== %s ====\n' "$*"; }
started=$SECONDS

command -v docker >/dev/null || { echo "docker is required" >&2; exit 1; }
docker compose version >/dev/null || { echo "docker compose v2 is required" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required (standard library only)" >&2; exit 1; }

[ -f .env ] || cp .env.example .env
export MLFLOW_PORT="${MLFLOW_PORT:-5001}"   # 5000 is taken by AirPlay Receiver on macOS 12 and later
export AIRFLOW_UID="${AIRFLOW_UID:-$(id -u)}"
export GIT_SHA="${GIT_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
# The folders the containers write to are created here, so they belong to you, not to root.
mkdir -p .runtime/{data,mlartifacts,logs,workspace,airflow-logs,state,export} reports serving/model

# Outputs of an earlier run (the committed evidence, for example) must not mix with this run's.
find reports -mindepth 1 ! -name .gitkeep -delete 2>/dev/null || true

step "1/8 Build images and start Postgres, MLflow and Airflow"
docker compose build
docker compose up -d postgres mlflow airflow-init airflow-apiserver airflow-scheduler airflow-dag-processor
python3 scripts/dagctl.py wait-stack

step "2/8 Training DAG"
python3 scripts/dagctl.py run phishing_training --timeout 7200

step "3/8 Build and start the API container and the Evidently dashboard"
API_IMAGE_TAG="$(python3 -c "import json; print(json.load(open('serving/model/model_info.json'))['semver'])")"
export API_IMAGE_TAG
echo "Serving model version ${API_IMAGE_TAG}"
docker compose --profile serve build api evidently-ui
docker compose --profile serve up -d api evidently-ui
python3 scripts/dagctl.py wait-http http://localhost:8000/health
python3 scripts/dagctl.py wait-http http://localhost:8001/

# The gate runs before the API tests: their deliberately refused requests are ordinary
# traffic to the monitor, so the scheduled run that checks their window is meant to be red.
step "4/8 Scheduled monitoring: require a fresh successful run before any test traffic"
python3 scripts/dagctl.py wait-scheduled phishing_monitoring --unpause --timeout 900

step "5/8 Tests against the running API"
docker compose exec -T airflow-scheduler bash -c \
    "cd /opt/project && API_URL=http://api:8000 /opt/ml-venv/bin/python -m pytest tests/test_live_api.py -v -p no:cacheprovider"
./scripts/api_demo.sh

step "6/8 Production validation DAG"
python3 scripts/dagctl.py run phishing_production_validation --timeout 5400

step "7/8 Export the MLflow tracking data"
docker compose exec -T airflow-scheduler bash -c "cd /opt/project && /opt/ml-venv/bin/python tools/export_mlflow.py"
docker compose exec -T postgres pg_dump -U airflow mlflow | gzip > .runtime/export/mlflow-db.sql.gz
tar -czf .runtime/export/mlflow-artifacts.tar.gz -C .runtime mlartifacts

step "8/8 Alert assertions"
python3 tools/check_alerts.py

echo
echo "Pipeline finished in $((SECONDS - started)) seconds."
echo "Airflow http://localhost:8080  MLflow http://localhost:${MLFLOW_PORT}  API docs http://localhost:8000/docs  Evidently http://localhost:8001"
