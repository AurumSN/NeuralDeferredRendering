import os
import time
import uuid
from pathlib import Path

import torch

from .nets import build_model


def save_checkpoint(path, model, spec, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "spec": spec,
        "extra": extra or {},
        "saved_at": time.time(),
    }
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")

    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path, device="cpu"):
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
        spec = payload["spec"]
        model = build_model(spec["arch"], spec["in_channels"], spec.get("params"))
        model.load_state_dict(payload["state_dict"])
    except Exception as e:
        raise ValueError(f"cannot load checkpoint {path}: {type(e).__name__}: {e}") from e

    return model.to(device).eval(), spec, payload.get("extra", {})
