import logging
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from .config import load_config

cfg = load_config()

Path(cfg["log_file"]).parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(cfg["log_file"]), logging.StreamHandler()],
)

log = logging.getLogger(cfg["service_name"])

STATIC = Path(__file__).parent / "static"
_http = cfg.get("http", {})
_transport = None
_client = None


def client():
    global _client

    if _client is None:
        timeout = httpx.Timeout(float(_http.get("read_timeout_sec", 60)), connect=float(_http.get("connect_timeout_sec", 3)))
        _client = httpx.AsyncClient(base_url=cfg["web_master_url"], timeout=timeout, transport=_transport)

    return _client


app = FastAPI(title=cfg["service_name"])


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        log.exception("%s %s -> unhandled error", request.method, request.url.path)

        return JSONResponse({"detail": "internal server error"}, status_code=500)

    log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)

    return response


@app.get("/health")
def health():
    return {"service": cfg["service_name"], "status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")


@app.api_route("/api/{path:path}", methods=["GET", "POST"], include_in_schema=False)
async def proxy(path: str, request: Request):
    body = await request.body()

    try:
        r = await client().request(request.method, f"/{path}", params=list(request.query_params.multi_items()),
                             content=body or None,
                             headers={"content-type": request.headers["content-type"]} if body else None)
    except httpx.TimeoutException:
        return JSONResponse({"detail": "web-master: timeout"}, status_code=504)
    except httpx.HTTPError as e:
        log.warning("web-master unreachable: %s", type(e).__name__)

        return JSONResponse({"detail": f"web-master: unreachable ({type(e).__name__})"}, status_code=502)

    return Response(r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type", "application/json"))
