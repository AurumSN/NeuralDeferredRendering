import logging
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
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

DATASET_DIR = Path(cfg["dataset_dir"])
FILE_PATTERN = cfg.get("file_pattern", "*")
BATCH_SIZE = int(cfg.get("batch_size", 8))
MAX_BATCH_SIZE = int(cfg.get("max_batch_size", 64))

_lock = threading.Lock()
_files = None
_meta_cache = {}
_cursor = 0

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


def _list_files():
    global _files

    if _files is None:
        if not DATASET_DIR.is_dir():
            raise HTTPException(503, f"dataset_dir not found: {DATASET_DIR}")

        found = sorted(p.name for p in DATASET_DIR.glob(FILE_PATTERN) if p.is_file())
        log.info("dataset scanned: %d files match %r in %s", len(found), FILE_PATTERN, DATASET_DIR)

        if not found:
            raise HTTPException(503, f"no files matching {FILE_PATTERN!r} in {DATASET_DIR}")

        _files = found

    return _files


def _read_meta(name):
    if name in _meta_cache:
        return _meta_cache[name]

    meta = {}
    path = DATASET_DIR / name

    if path.suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = {
                    "scene_id": int(z["scene_id"]),
                    "frame_id": int(z["frame_id"]),
                    "split": str(z["split"]),
                    "resolution": int(z["material"].shape[0]),
                    "camera": {
                        "pos": z["cam_pos"].tolist(),
                        "target": z["cam_target"].tolist(),
                        "fov_deg": float(z["fov_deg"]),
                    },
                    "light": {
                        "pos": z["light_pos"].tolist(),
                        "color": z["light_color"].tolist(),
                    },
                }
        except Exception as e:
            log.warning("cannot read metadata of %s: %s: %s", name, type(e).__name__, e)
            meta = None

    _meta_cache[name] = meta

    return meta


@app.get("/health")
def health():
    if not DATASET_DIR.is_dir():
        return JSONResponse(
            {"service": cfg["service_name"], "status": f"dataset_dir not found: {DATASET_DIR}"},
            status_code=503,
        )

    return {"service": cfg["service_name"], "status": "ok"}


@app.get("/info")
def info():
    with _lock:
        files = _list_files()

        return {
            "total": len(files),
            "cursor": _cursor,
            "remaining": len(files) - _cursor,
            "file_pattern": FILE_PATTERN,
            "batch_size": BATCH_SIZE,
        }


@app.get("/batch")
def get_batch(size: int | None = None):
    global _cursor

    size = BATCH_SIZE if size is None else size

    if size <= 0 or size > MAX_BATCH_SIZE:
        raise HTTPException(400, f"size must be in 1..{MAX_BATCH_SIZE}")

    with _lock:
        files = _list_files()

        if _cursor >= len(files):
            raise HTTPException(410, "dataset exhausted, call POST /reset")

        start = _cursor
        names = files[start:start + size]
        _cursor += len(names)
        total = len(files)

    items = [
        {"name": n, "size_bytes": (DATASET_DIR / n).stat().st_size, "meta": _read_meta(n)}
        for n in names
    ]
    log.info("batch cursor=%d size=%d returned=%d", start, size, len(items))

    return {"items": items, "cursor": start, "next_cursor": start + len(items), "total": total}


@app.get("/files/{name}")
def get_file(name: str):
    with _lock:
        files = _list_files()

    if name not in files:
        raise HTTPException(404, f"file not found: {name}")

    return FileResponse(DATASET_DIR / name, media_type="application/octet-stream", filename=name)


@app.post("/reset")
def reset():
    global _cursor, _files

    with _lock:
        _cursor, _files = 0, None
        _meta_cache.clear()

    log.info("cursor reset")

    return {"status": "reset"}
