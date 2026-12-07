import logging
import threading
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import experiments, report
from .clients import detail, option, request

log = logging.getLogger("web-master")

router = APIRouter(prefix="/scenarios", tags=["ml scenarios"])

NAME = r"^[A-Za-z0-9_-]{1,64}$"
ML = "ml-service"
RUNNING = ("queued", "running")


def ml(method, path, ok=(200,), **kwargs):
    r = request(ML, method, path, **kwargs)

    if r.status_code not in ok:
        raise HTTPException(r.status_code if 400 <= r.status_code < 500 else 502, f"{ML}: {detail(r)}")

    return r.json()


class TrainParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arch: str | None = None
    params: dict | None = None
    groups: list[str] | None = None
    fourier_bands: int | None = None
    epochs: int | None = None
    batch_size: int | None = None
    lr: float | None = None
    loss: Literal["mse", "l1"] | None = None
    seed: int | None = None
    max_train_frames: int | None = None
    max_val_frames: int | None = None


class TrainBody(TrainParams):
    name: str = Field(pattern=NAME, description="model name; the version is assigned by the registry")


class RenderBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int | None = None
    name: str | None = Field(None, pattern=NAME, description="latest version of this model")
    frame_id: int
    include_images: bool = True

    @model_validator(mode="after")
    def _one_of(self):
        if (self.model_id is None) == (self.name is None):
            raise ValueError("give exactly one of model_id or name")

        return self


class AblationBody(TrainParams):
    name_prefix: str = Field("abl", pattern=r"^[A-Za-z0-9_-]{1,40}$")


def _dump(body, **exclude):
    return {k: v for k, v in body.model_dump(exclude_none=True).items() if k not in exclude}


def wait_job(job_id, timeout):
    interval = float(option("scenarios", "poll_interval_sec", 1.0))
    end = time.time() + timeout

    while True:
        job = ml("GET", f"/jobs/{job_id}")

        if job["status"] not in RUNNING:
            return job

        if time.time() >= end:
            request(ML, "POST", f"/jobs/{job_id}/cancel")

            raise TimeoutError(f"job {job_id} did not finish in {timeout:.0f} s (cancel requested)")

        time.sleep(interval)


def start_job(body, timeout):
    interval = float(option("scenarios", "poll_interval_sec", 1.0))
    end = time.time() + timeout

    while True:
        r = request(ML, "POST", "/train", json=body)

        if r.status_code == 202:
            return r.json()

        if r.status_code == 409 and time.time() < end:
            time.sleep(interval)
            continue

        raise HTTPException(r.status_code if 400 <= r.status_code < 500 else 502, f"{ML}: {detail(r)}")


@router.post(
    "/train", status_code=202,
    summary="Scenario 2 (ML): train a model on the dataset in Storage",
    description="Starts a training job in ML Service and records an experiment. Training runs in the background: "
                "poll GET /scenarios/train/{experiment_id} (wait_sec lets the server wait for the result). "
                "The trained model is registered in Storage automatically. Omitted fields use the ML Service config.",
)
def train(body: TrainBody):
    exp_id = experiments.create("train", _dump(body))

    try:
        job = start_job(_dump(body), timeout=0)
    except HTTPException as e:
        experiments.update(exp_id, "failed", {"error": e.detail, "http_status": e.status_code})
        raise

    experiments.update(exp_id, "running", {"job_id": job["id"]})

    return {"experiment_id": exp_id, "status": "running", "job_id": job["id"]}


@router.get("/train/{experiment_id}", summary="State of a training run (wait_sec: wait for the end, up to this long)")
def train_status(experiment_id: int, wait_sec: float = Query(0, ge=0, le=60)):
    exp = experiments.get(experiment_id, ["train"])
    job_id = exp["result"].get("job_id")

    if exp["status"] in ("done", "failed") or not job_id:
        return {"experiment_id": exp["id"], "status": exp["status"], "result": exp["result"]}

    end = time.time() + wait_sec

    while True:
        job = ml("GET", f"/jobs/{job_id}")

        if job["status"] not in RUNNING or time.time() >= end:
            break

        time.sleep(0.5)

    view = {"status": job["status"], "epoch": job["epoch"], "epochs": job["epochs"],
            "last": job["history"][-1] if job["history"] else None}

    if job["status"] == "done":
        experiments.update(exp["id"], "done", {"job_id": job_id, **job["result"]})

        return {"experiment_id": exp["id"], "status": "done", "job": view, "result": job["result"]}

    if job["status"] in ("failed", "cancelled"):
        result = {"job_id": job_id, "error": job["error"] or "training was cancelled", "job_status": job["status"]}
        experiments.update(exp["id"], "failed", result)

        return {"experiment_id": exp["id"], "status": "failed", "job": view, "result": result}

    return {"experiment_id": exp["id"], "status": "running", "job": view}


@router.post(
    "/render",
    summary="Scenario 3: render a frame with a trained model and compare with the ground truth",
    description="Runs the model on the G-buffer of a stored frame. Returns quality metrics against the reference "
                "and, with include_images, PNG images (base64) of the prediction and the reference.",
)
def render(body: RenderBody):
    exp_id = experiments.create("render", _dump(body, include_images=True))

    try:
        out = ml("POST", "/predict", json=body.model_dump(exclude_none=True))
    except HTTPException as e:
        experiments.update(exp_id, "failed", {"error": e.detail, "http_status": e.status_code})
        raise

    experiments.update(exp_id, "done", {k: out[k] for k in ("model", "frame", "size", "metrics")})

    return {"experiment_id": exp_id, "status": "done", **out}


_active = {"id": None}
_active_lock = threading.Lock()


def plan_variants(prefix, groups):
    variants = [{"label": "full", "groups": list(groups)}]

    if len(groups) > 1:
        variants += [{"label": f"no-{g}", "groups": [x for x in groups if x != g]} for g in groups]

    for v in variants:
        v.update(model_name=f"{prefix}-{v['label']}", status="pending")

    return variants


def _variant_metrics(job_result, variant):
    m = job_result["metrics"]
    variant.update(model_id=job_result["model_id"], version=job_result["version"], best_epoch=m.get("best_epoch"),
                   val=m.get("val"), test=m.get("test"))
    variant["in_channels"] = ml("GET", f"/models/{job_result['model_id']}")["spec"]["in_channels"]


def _run_ablation(exp_id, base, variants):
    timeout = float(option("scenarios", "job_timeout_sec", 1800))
    result = {"variants": variants, "finished": 0, "total": len(variants)}
    failed = 0

    try:
        for v in variants:
            v["status"] = "running"
            experiments.update(exp_id, "running", result)

            try:
                job = start_job({**base, "name": v["model_name"], "groups": v["groups"]}, timeout)
                v["job_id"] = job["id"]
                done = wait_job(job["id"], timeout)

                if done["status"] != "done":
                    raise RuntimeError(done["error"] or f"job {done['status']}")

                _variant_metrics(done["result"], v)
                v["status"] = "done"
            except Exception as e:
                failed += 1
                v["status"], v["error"] = "failed", str(getattr(e, "detail", e))
                log.warning("ablation %s: variant %s failed: %s", exp_id, v["label"], v["error"])

            result["finished"] += 1

        experiments.update(exp_id, "failed" if failed else "done", result)
    except Exception as e:
        log.exception("ablation %s crashed", exp_id)
        result["error"] = f"{type(e).__name__}: {e}"
        experiments.update(exp_id, "failed", result)
    finally:
        with _active_lock:
            _active["id"] = None

    log.info("ablation %s finished: %d/%d variants failed", exp_id, failed, len(variants))


@router.post(
    "/ablation", status_code=202,
    summary="Scenario 4 (ML): ablation study over feature groups",
    description="Trains the model with all feature groups and then once without each group (drop-one), with the "
                "same hyper-parameters and seed, and records val/test quality for each variant. Runs in the "
                "background, one ablation at a time. Progress: GET /scenarios/ablation/{id}; "
                "report: GET /scenarios/report/{id}.",
)
def ablation(body: AblationBody):
    all_groups = ml("GET", "/info")["groups"]
    groups = list(dict.fromkeys(body.groups or all_groups))
    unknown = [g for g in groups if g not in all_groups]

    if unknown:
        raise HTTPException(422, f"unknown feature groups {unknown}, available: {all_groups}")

    base = _dump(body, name_prefix=True, groups=True)
    variants = plan_variants(body.name_prefix, groups)

    with _active_lock:
        if _active["id"] is not None:
            raise HTTPException(409, f"ablation {_active['id']} is still running")

        exp_id = experiments.create("ablation", {**_dump(body), "groups": groups})
        _active["id"] = exp_id

    result = {"variants": variants, "finished": 0, "total": len(variants)}
    experiments.update(exp_id, "running", result)
    threading.Thread(target=_run_ablation, args=(exp_id, base, variants), name=f"ablation-{exp_id}", daemon=True).start()

    return {"experiment_id": exp_id, "status": "running", "variants": [v["model_name"] for v in variants]}


@router.get("/ablation/{experiment_id}", summary="Ablation progress and results")
def ablation_status(experiment_id: int):
    exp = experiments.get(experiment_id, ["ablation"])

    return {"experiment_id": exp["id"], "status": exp["status"], "params": exp["params"], **exp["result"]}


@router.get(
    "/report/{experiment_id}",
    summary="Scenario 5: report for a training or ablation run (HTML, or JSON with format=json)",
)
def make_report(experiment_id: int, format: Literal["html", "json"] = "html"):
    exp = experiments.get(experiment_id, ["train", "ablation"])
    data = report.summarize(exp)

    if format == "json":
        return data

    return Response(report.render_html(data), media_type="text/html; charset=utf-8")
