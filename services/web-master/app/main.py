import logging
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import data, ml_scenarios, scenarios
from .config import load_config

cfg = load_config()

Path(cfg["log_file"]).parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(cfg["log_file"]), logging.StreamHandler()],
)

log = logging.getLogger(cfg["service_name"])

app = FastAPI(title=cfg["service_name"])


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        log.exception("%s %s -> unhandled error", request.method, request.url.path)

        return JSONResponse({"detail": "internal server error"}, status_code=500)

    ms = (time.perf_counter() - start) * 1000
    target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    log.info("%s %s -> %d (%.1f ms)", request.method, target, response.status_code, ms)

    return response


@app.get("/health")
def health():
    return {"service": cfg["service_name"], "status": "ok"}


@app.get("/status", summary="System status")
def status():
    result = {}

    for name, url in cfg["services"].items():
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            result[name] = "ok" if r.status_code == 200 else f"http {r.status_code}"
        except httpx.HTTPError as e:
            result[name] = f"unreachable: {type(e).__name__}"

    return result


app.include_router(scenarios.router)
app.include_router(ml_scenarios.router)
app.include_router(data.router)
