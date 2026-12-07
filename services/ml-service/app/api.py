import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from .datasets import FrameDataset
from .features import GROUPS, build_features, check_groups, load_raw
from .jobs import JobBusy, JobManager, JobNotFound
from .metrics import mse_per_image, psnr, ssim
from .nets import ARCHITECTURES, new_model
from .pngio import png_b64
from .registry import ModelNotFound, ModelNotReady, ModelRegistry, RegistryError, summarize
from .storage_client import StorageError
from .trainer import make_dataset, run_training
from .training import evaluate, resolve_device

NAME = r"^[A-Za-z0-9_-]{1,64}$"


class TrainRequest(BaseModel):
    name: str = Field(pattern=NAME)
    arch: str | None = None
    params: dict | None = None
    groups: list[str] | None = None
    fourier_bands: int | None = Field(None, ge=0, le=10)
    epochs: int | None = Field(None, ge=1, le=1000)
    batch_size: int | None = Field(None, ge=1, le=256)
    lr: float | None = Field(None, gt=0, le=1)
    loss: Literal["mse", "l1"] | None = None
    seed: int | None = None
    max_train_frames: int | None = Field(None, ge=1)
    max_val_frames: int | None = Field(None, ge=1)

    @field_validator("groups")
    @classmethod
    def _groups(cls, v):
        return None if v is None else check_groups(v)


class ModelRef(BaseModel):
    model_id: int | None = None
    name: str | None = Field(None, pattern=NAME)

    @model_validator(mode="after")
    def _one_of(self):
        if (self.model_id is None) == (self.name is None):
            raise ValueError("give exactly one of model_id or name (name means the latest version)")

        return self


class PredictRequest(ModelRef):
    frame_id: int
    include_images: bool = False


class EvaluateRequest(ModelRef):
    split: Literal["train", "val", "test"] = "test"
    max_frames: int | None = Field(None, ge=1)
    save: bool = False


def _clean(d):
    return {k: v for k, v in d.items() if v is not None}


def create_app(cfg, log, storage):
    cache_dir = Path(cfg.get("cache_dir", "/app/cache"))
    tr_cfg = cfg.get("training", {})
    feat_cfg = cfg.get("features", {})
    md_cfg = cfg.get("model_defaults", {})
    device, device_info = resolve_device(tr_cfg.get("device", "cpu"))
    cache_gb = float(tr_cfg.get("feature_cache_gb", 6.0))
    if device_info.get("warning"):
        log.warning(device_info["warning"])
    log.info("compute device: %s", device_info)
    registry = ModelRegistry(storage, cache_dir)
    jobs = JobManager()
    loaded, loaded_lock = OrderedDict(), threading.Lock()
    started = time.time()
    app = FastAPI(title=cfg["service_name"])

    def defaults():
        return {
            "arch": md_cfg.get("arch", "mlp"), "params": dict(md_cfg.get("params", {})),
            "groups": list(feat_cfg.get("groups", GROUPS)), "fourier_bands": feat_cfg.get("fourier_bands", 4),
            "epochs": tr_cfg.get("epochs", 30), "batch_size": tr_cfg.get("batch_size", 4),
            "lr": tr_cfg.get("lr", 1e-3), "loss": tr_cfg.get("loss", "mse"), "seed": tr_cfg.get("seed", 0),
        }

    def get_model(record):
        with loaded_lock:
            if record["id"] in loaded:
                loaded.move_to_end(record["id"])

                return loaded[record["id"]]

        model, spec, _ = registry.load(record, device)

        with loaded_lock:
            loaded[record["id"]] = (model, spec)

            while len(loaded) > 4:
                loaded.popitem(last=False)

        return model, spec

    def forget(model_id):
        with loaded_lock:
            loaded.pop(model_id, None)

    def resolve(ref):
        return registry.resolve(model_id=ref.model_id, name=ref.name)

    @app.exception_handler(ModelNotFound)
    async def _nf(request, e):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(ModelNotReady)
    async def _nr(request, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(RegistryError)
    async def _re(request, e):
        return JSONResponse({"detail": str(e)}, status_code=502)

    @app.exception_handler(StorageError)
    async def _se(request, e):
        log.error("storage error: %s", e)

        return JSONResponse({"detail": str(e)}, status_code=502)

    @app.exception_handler(ValueError)
    async def _ve(request, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        t0 = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            log.exception("%s %s -> unhandled error", request.method, request.url.path)

            return JSONResponse({"detail": "internal server error"}, status_code=500)

        log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t0) * 1000)

        return response

    @app.get("/health")
    def health():
        try:
            ok = storage.request("GET", "/health").status_code == 200
        except StorageError:
            ok = False

        if not ok:
            return JSONResponse({"service": cfg["service_name"], "status": "storage unavailable"}, status_code=503)

        return {"service": cfg["service_name"], "status": "ok"}

    @app.get("/info")
    def info():
        return {"architectures": sorted(ARCHITECTURES), "groups": list(GROUPS), "defaults": defaults(),
                "device": str(device), "torch": torch.__version__, "device_info": device_info,
                "feature_cache_gb": cache_gb}

    @app.get("/summary")
    def summary():
        records = registry.list()
        latest = {}

        for r in records:
            if r["name"] not in latest or r["version"] > latest[r["name"]]["version"]:
                latest[r["name"]] = r

        return {"service": cfg["service_name"], "uptime_s": round(time.time() - started, 1),
                "models": {"total": len(records), "names": len(latest),
                           "latest": [summarize(r) for r in sorted(latest.values(), key=lambda r: r["name"])]},
                "jobs": jobs.counts(), "loaded_in_memory": len(loaded), "device": str(device)}

    @app.get("/models")
    def list_models(name: str | None = None, kind: str | None = None):
        return {"items": [summarize(r) for r in registry.list(name=name, kind=kind)]}

    @app.get("/models/{model_id}")
    def get_model_info(model_id: int):
        return summarize(registry.get(model_id))

    @app.delete("/models/{model_id}", status_code=204)
    def delete_model(model_id: int):
        registry.delete(model_id)
        forget(model_id)

    @app.post("/train", status_code=202)
    def start_training(req: TrainRequest):
        full = {**defaults(), **_clean(req.model_dump())}
        full["params"] = req.params if req.params is not None else (
            defaults()["params"] if full["arch"] == defaults()["arch"] else {})

        try:
            new_model(full["arch"], full["groups"], full["fourier_bands"], full["params"])
        except TypeError as e:
            raise HTTPException(422, f"bad model params: {e}")

        try:
            job = jobs.submit("train", full, lambda j: run_training(j, full, storage, registry, cache_dir, device, cache_gb))
        except JobBusy as e:
            raise HTTPException(409, str(e))

        return job.to_dict()

    @app.get("/jobs")
    def list_jobs():
        return {"items": [j.to_dict(with_history=False) for j in jobs.list()]}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        try:
            return jobs.get(job_id).to_dict()
        except JobNotFound:
            raise HTTPException(404, f"job {job_id} not found")

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        try:
            return jobs.cancel(job_id).to_dict(with_history=False)
        except JobNotFound:
            raise HTTPException(404, f"job {job_id} not found")

    def frame_file(frame_id):
        r = storage.request("GET", f"/frames/{frame_id}")

        if r.status_code == 404:
            raise HTTPException(404, f"frame {frame_id} not found")

        if r.status_code != 200:
            raise StorageError(f"storage: GET /frames/{frame_id} -> {r.status_code}")

        fr = r.json()

        return fr, storage.ensure_local(fr["gbuffer_path"], cache_dir)

    @app.post("/predict")
    def predict(req: PredictRequest):
        record = resolve(req)
        model, spec = get_model(record)
        fr, path = frame_file(req.frame_id)
        x, y, hit = build_features(load_raw(path), spec["groups"], spec["fourier_bands"])
        xt = torch.from_numpy(x)[None].to(device)

        with torch.no_grad():
            pred = model(xt).cpu()

        pred = pred * torch.from_numpy(hit)[None, None].to(pred.dtype)
        yt, mask = torch.from_numpy(y)[None], torch.from_numpy(hit)[None]
        out = {"model": {"id": record["id"], "name": record["name"], "version": record["version"]},
               "frame": {"id": fr["id"], "scene": fr.get("scene"), "split": fr.get("split")},
               "size": [int(x.shape[1]), int(x.shape[2])],
               "metrics": {"mse": mse_per_image(pred, yt, mask).item(), "psnr": psnr(pred, yt, mask).item(),
                           "ssim": ssim(pred, yt, mask).item()}}

        if req.include_images:
            out["images"] = {"prediction_png": png_b64(pred[0].permute(1, 2, 0).numpy()),
                             "target_png": png_b64((yt[0] * mask[0]).permute(1, 2, 0).numpy())}

        return out

    @app.post("/evaluate")
    def evaluate_model(req: EvaluateRequest):
        record = resolve(req)
        model, spec = get_model(record)
        ds, frames = make_dataset(storage, req.split, cache_dir, spec, req.max_frames, device, cache_gb)

        if len(ds) == 0:
            raise HTTPException(404, f"no frames in split {req.split!r}")

        res = evaluate(model, ds, 8, device)

        if req.save:
            registry.update_metrics(record["id"], {f"eval_{req.split}": res})

        return {"model_id": record["id"], "name": record["name"], "version": record["version"],
                "split": req.split, "metrics": res}

    return app
