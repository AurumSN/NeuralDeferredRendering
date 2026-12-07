import logging
import time

import torch
from torch.utils.data import DataLoader

from .metrics import mse_per_image, psnr, ssim

log = logging.getLogger("ml-service")


def pick_device(name="cpu"):
    if isinstance(name, torch.device):
        return name

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(name)


def masked_loss(pred, target, mask, kind="mse"):
    if kind not in ("mse", "l1"):
        raise ValueError(f"loss must be 'mse' or 'l1', got {kind!r}")

    diff = pred - target
    err = diff ** 2 if kind == "mse" else diff.abs()
    m = mask.unsqueeze(1).to(err.dtype)

    return (err * m).sum() / (m.sum() * pred.shape[1]).clamp_min(1.0)


@torch.no_grad()
def evaluate(model, dataset, batch_size=8, device="cpu"):
    device = pick_device(device)
    was_training = model.training
    model.to(device).eval()
    sums, n = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}, 0

    for x, y, m in DataLoader(dataset, batch_size=batch_size):
        x, y, m = x.to(device), y.to(device), m.to(device)
        pred = model(x)
        sums["mse"] += mse_per_image(pred, y, m).sum().item()
        sums["psnr"] += psnr(pred, y, m).sum().item()
        sums["ssim"] += ssim(pred, y, m).sum().item()
        n += x.shape[0]

    model.train(was_training)

    if n == 0:
        raise ValueError("cannot evaluate on an empty dataset")

    return {**{k: v / n for k, v in sums.items()}, "frames": n}


def train(model, train_ds, val_ds=None, *, epochs=20, batch_size=4, lr=1e-3, loss="mse",
          device="cpu", seed=0, keep_best=True, on_epoch=None, should_stop=None):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")

    masked_loss(torch.zeros(1, 3, 1, 1), torch.zeros(1, 3, 1, 1), torch.ones(1, 1, 1), loss)     # проверка имени лосса

    device = pick_device(device)
    model.to(device)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, best, stopped = [], None, False

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0

        for x, y, m in loader:
            if should_stop is not None and should_stop():
                stopped = True
                break

            x, y, m = x.to(device), y.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            batch_loss = masked_loss(model(x), y, m, loss)
            batch_loss.backward()
            opt.step()
            total += batch_loss.item() * x.shape[0]
            count += x.shape[0]

        if count == 0:
            break

        rec = {"epoch": epoch, "train_loss": total / count}

        if val_ds is not None:
            rec.update({f"val_{k}": v for k, v in evaluate(model, val_ds, batch_size, device).items() if k != "frames"})

            if keep_best and (best is None or rec["val_psnr"] > best["psnr"]):
                best = {"epoch": epoch, "psnr": rec["val_psnr"],
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

        rec["seconds"] = time.time() - started
        history.append(rec)
        log.info("epoch %d/%d: %s", epoch, epochs, {k: round(v, 5) for k, v in rec.items() if k != "epoch"})

        if on_epoch is not None:
            on_epoch(rec)

        if stopped:
            break

    if best is not None:
        model.load_state_dict(best["state"])

    return {"history": history, "stopped": stopped, "best_epoch": best["epoch"] if best else None}
