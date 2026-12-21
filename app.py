import json
import os
import time
import uuid
from datetime import datetime, timezone

import joblib
from fastapi import FastAPI, Request

from inputs import Message

app = FastAPI(title="Маршрутизация обращений")
release = joblib.load(os.getenv("MODEL_PATH", "build/releases/candidate.joblib"))
model = release["model"]
version = f"{release['version']}-v{release['registry']}"


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = time.perf_counter()
    request_id = uuid.uuid4().hex
    status = 500
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        status = response.status_code
        return response
    finally:
        print(json.dumps({
            "time": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "path": getattr(request.scope.get("route"), "path", "unknown"),
            "status": status,
            "version": version,
            "label": getattr(request.state, "label", None),
            "chars": getattr(request.state, "chars", None),
            "ms": round((time.perf_counter() - start) * 1000, 3),
        }), flush=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/version")
def get_version() -> dict[str, str]:
    return {"version": version, "run_id": release["run_id"], "source_sha256": release["source_sha256"]}


@app.post("/predict")
def predict(message: Message, request: Request) -> dict[str, str]:
    request.state.chars = len(message.text)
    request.state.label = str(model.predict([message.text])[0])
    return {"label": request.state.label, "version": version}
