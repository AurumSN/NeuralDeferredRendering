import hashlib
import logging

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from .clients import detail, request

log = logging.getLogger("web-master")

router = APIRouter(prefix="/scenarios", tags=["scenarios"])


def _frame_record(path, meta):
    return {
        "scene": f"s{meta['scene_id']:03d}",
        "split": meta["split"],
        "camera": meta["camera"],
        "light": meta["light"],
        "gbuffer_path": path,
        "target_path": path,
    }


def _store_frame(item):
    name, meta = item["name"], item.get("meta")

    if not meta:
        raise ValueError("frame metadata unavailable (unreadable file)")

    r = request("collector", "GET", f"/files/{name}")

    if r.status_code != 200:
        raise ValueError(f"collector: GET /files/{name} -> {r.status_code}")

    data = r.content

    if len(data) != item["size_bytes"]:
        raise ValueError(f"size mismatch: got {len(data)} of {item['size_bytes']} bytes")

    path = f"frames/{name}"
    r = request("storage", "PUT", f"/files/{path}", content=data,
                headers={"X-Content-SHA256": hashlib.sha256(data).hexdigest()})

    if r.status_code not in (200, 201):
        raise ValueError(f"storage: PUT /files/{path} -> {r.status_code}: {detail(r)}")

    record = _frame_record(path, meta)

    r = request("storage", "GET", "/frames", params={"gbuffer_path": path, "limit": 1})

    if r.status_code != 200:
        raise ValueError(f"storage: GET /frames -> {r.status_code}: {detail(r)}")

    existing = r.json()["items"]

    if existing:
        r = request("storage", "PATCH", f"/frames/{existing[0]['id']}", json=record)
        ok, outcome = 200, "updated"
    else:
        r = request("storage", "POST", "/frames", json=record)
        ok, outcome = 201, "created"

    if r.status_code != ok:
        raise ValueError(f"storage: frame record -> {r.status_code}: {detail(r)}")

    return outcome


def _run_load_data(size, reset):
    if reset:
        request("collector", "POST", "/reset")

    r = request("collector", "GET", "/batch", params={"size": size})

    if r.status_code == 410:
        raise HTTPException(409, "dataset exhausted: call again with reset=true")

    if 400 <= r.status_code < 500:
        raise HTTPException(400, f"collector rejected the request: {detail(r)}")

    batch = r.json()
    created, updated, failed = 0, 0, []

    for item in batch["items"]:
        try:
            outcome = _store_frame(item)
        except HTTPException as e:
            failed.append({"name": item["name"], "error": e.detail})
        except Exception as e:
            log.warning("frame %s failed: %s: %s", item["name"], type(e).__name__, e)
            failed.append({"name": item["name"], "error": str(e)})
        else:
            created += outcome == "created"
            updated += outcome == "updated"

    return {
        "requested": size,
        "loaded": created + updated,
        "created": created,
        "updated": updated,
        "failed": failed,
        "collector": {"cursor": batch["next_cursor"], "total": batch["total"]},
    }


@router.post(
    "/load_data",
    summary="Scenario 1: load a batch of frames from Collector into Storage",
    description="Takes the next batch from Collector, transfers the files to Storage (sha256-verified) and "
                "creates or updates the records in frames. reset=true restarts the dataset from the beginning. "
                "Returns 207 if some frames failed to load.",
)
def load_data(size: int = Query(8, ge=1, le=64), reset: bool = False):
    r = request("storage", "POST", "/experiments", json={
        "scenario": "load_data", "params": {"size": size, "reset": reset}, "status": "running",
    })

    if r.status_code != 201:
        raise HTTPException(502, f"storage: cannot create experiment: {r.status_code}: {detail(r)}")

    exp_id = r.json()["id"]

    def finish(status, result):
        try:
            request("storage", "PATCH", f"/experiments/{exp_id}", json={"status": status, "result": result})
        except HTTPException:
            log.exception("cannot update experiment %s", exp_id)

    try:
        report = _run_load_data(size, reset)
    except HTTPException as e:
        finish("failed", {"error": e.detail, "http_status": e.status_code})
        raise
    except Exception as e:
        finish("failed", {"error": f"{type(e).__name__}: {e}"})
        raise

    status = "failed" if report["failed"] else "done"
    finish(status, report)
    log.info("load_data experiment=%d status=%s loaded=%d failed=%d",
             exp_id, status, report["loaded"], len(report["failed"]))

    return JSONResponse({"experiment_id": exp_id, "status": status, **report},
                        status_code=207 if report["failed"] else 200)
