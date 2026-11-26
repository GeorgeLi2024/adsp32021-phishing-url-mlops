"""Prediction API for the registered phishing URL model (FastAPI).

Endpoints
  GET  /health    model name, registry version, semantic version and threshold
  POST /predict   {"urls": ["https://...", ...]}  ->  one prediction per URL

Every input is written to the prediction log (JSON lines); a request that reached the
model also records the time it took. A second operational journal writes every request into system-timed, closed
five-minute windows for scheduled monitoring. The request header can still label the
synthetic demonstration batches without selecting an operational monitoring window.
"""

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI, Header, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from phishing.traffic import append_operational_records

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
PREDICTION_LOG = Path(os.environ.get("PREDICTION_LOG", "/app/logs/predictions.jsonl"))

# Load the model once at start-up. model_info.json is written by the registry export
# and says which registered version this container serves. joblib uses pickle, so it
# only ever loads the file this project's own export step wrote into the image.
MODEL = joblib.load(MODEL_DIR / "model.joblib")
INFO = json.loads((MODEL_DIR / "model_info.json").read_text())
THRESHOLD = INFO["threshold"]
MAX_URL_LENGTH = INFO["max_url_length"]

app = FastAPI(title="Phishing URL classifier",
              description="Scores raw URLs with the champion model from the MLflow registry.",
              version=INFO["semver"])
_log_lock = threading.Lock()


class PredictRequest(BaseModel):
    """Request body. Unknown fields are refused, so a changed client schema is caught."""
    model_config = ConfigDict(extra="forbid")
    urls: list[str] = Field(min_length=1, max_length=INFO["max_urls_per_request"])


def write_log(records: list[dict]) -> None:
    """Append each request record once to both the legacy and operational journals."""
    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(record) + "\n" for record in records)
    with _log_lock, PREDICTION_LOG.open("a") as handle:
        handle.write(lines)
        handle.flush()
        os.fsync(handle.fileno())
        append_operational_records(PREDICTION_LOG.parent / "operational", records)


def check_url(url: str):
    """Reason a single URL cannot be scored, or None if it can."""
    if not url.strip():
        return "empty_url"
    if len(url) > MAX_URL_LENGTH:
        return "url_too_long"
    return None


@app.get("/health")
def health() -> dict:
    """Which registered model this container serves, and its decision threshold."""
    return {"status": "ok", **{key: INFO[key] for key in
            ("registered_model", "registry_version", "alias", "semver", "candidate", "data_version",
             "threshold")}}


@app.post("/predict")
def predict(body: PredictRequest, x_batch_id: str = Header(default="unlabelled")) -> dict:
    """Score each URL. URLs that fail the checks are returned with an error and not scored."""
    started = time.perf_counter()
    request_id, now = uuid.uuid4().hex, datetime.now(timezone.utc).isoformat()
    errors = [check_url(url) for url in body.urls]
    valid = [url for url, error in zip(body.urls, errors) if error is None]
    scores = iter(MODEL.predict_proba(valid)[:, 1] if valid else [])

    latency_ms = round(1000 * (time.perf_counter() - started), 3)   # time to score the whole request
    predictions, records = [], []
    for url, error in zip(body.urls, errors):
        score = None if error else float(next(scores))
        flagged = None if error else score >= THRESHOLD
        prediction_id = uuid.uuid4().hex
        predictions.append({"url": url, "phishing_probability": score,
                            "prediction_id": prediction_id,
                            "is_phishing": flagged, "error": error})
        records.append({"time": now, "batch": x_batch_id, "request_id": request_id,
                        "prediction_id": prediction_id,
                        "status": "rejected" if error else "accepted", "reason": error,
                        "items": 1, "url": url, "score": score, "flagged": flagged,
                        "latency_ms": latency_ms, "model_semver": INFO["semver"]})
    write_log(records)
    return {"model": INFO["registered_model"], "model_semver": INFO["semver"],
            "threshold": THRESHOLD, "predictions": predictions}


@app.exception_handler(RequestValidationError)
async def log_rejected_request(request: Request, exc: RequestValidationError):
    """A body that does not match the schema is refused (HTTP 422) and logged, with the
    number of inputs it carried, so the monitoring sees the rejection rate."""
    body = exc.body if isinstance(exc.body, dict) else {}
    lists = [value for value in body.values() if isinstance(value, list)]
    request_id = uuid.uuid4().hex
    write_log([{"time": datetime.now(timezone.utc).isoformat(),
                "batch": request.headers.get("x-batch-id", "unlabelled"),
                "request_id": request_id, "status": "rejected",
                "reason": "schema: " + ", ".join(sorted({error["type"] for error in exc.errors()})),
                "items": len(lists[0]) if lists else 1, "url": None, "score": None,
                "flagged": None, "model_semver": INFO["semver"]}])
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})
