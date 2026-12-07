import logging
from pathlib import Path

import torch

from .datasets import FrameDataset
from .nets import new_model
from .training import evaluate, train

log = logging.getLogger("ml-service")


def make_dataset(storage, split, cache_dir, spec, max_frames=None):
    frames = storage.fetch_frames(split, cache_dir, max_frames)

    return FrameDataset([p for p, _ in frames], spec["groups"], spec["fourier_bands"]), frames


def run_training(job, req, storage, registry, cache_dir, device):
    cache_dir = Path(cache_dir)
    torch.manual_seed(req["seed"])
    model, spec = new_model(req["arch"], req["groups"], req["fourier_bands"], req["params"])

    train_ds, frames = make_dataset(storage, "train", cache_dir, spec, req.get("max_train_frames"))

    if len(train_ds) == 0:
        raise ValueError("no frames in split 'train': collect a dataset and load it into Storage first")

    val_ds, _ = make_dataset(storage, "val", cache_dir, spec, req.get("max_val_frames"))
    val_ds = val_ds if len(val_ds) else None
    log.info("job %s: %d train / %d val frames, %d parameters", job.id, len(train_ds),
             len(val_ds) if val_ds else 0, sum(p.numel() for p in model.parameters()))

    res = train(model, train_ds, val_ds, epochs=req["epochs"], batch_size=req["batch_size"], lr=req["lr"],
                loss=req["loss"], device=device, seed=req["seed"], on_epoch=job.add_epoch,
                should_stop=job.stop.is_set)

    if res["stopped"]:
        return {"cancelled": True, "epochs_done": len(res["history"])}

    metrics = {"best_epoch": res["best_epoch"],
               "train_config": {k: req[k] for k in ("epochs", "batch_size", "lr", "loss", "seed")},
               "frames": {"train": len(train_ds), "val": len(val_ds) if val_ds else 0}}

    if val_ds is not None:
        metrics["val"] = evaluate(model, val_ds, req["batch_size"], device)

    test_ds, _ = make_dataset(storage, "test", cache_dir, spec, req.get("max_val_frames"))

    if len(test_ds):
        metrics["test"] = evaluate(model, test_ds, req["batch_size"], device)

    rec = registry.register(req["name"], model, spec, metrics=metrics, history=res["history"])

    return {"model_id": rec["id"], "name": rec["name"], "version": rec["version"], "metrics": metrics}
