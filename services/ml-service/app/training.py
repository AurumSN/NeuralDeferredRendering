import logging
import time

import torch
from torch.utils.data import DataLoader

from .metrics import mse_per_image, psnr, ssim

log = logging.getLogger("ml-service")


def resolve_device(name="cpu"):
    requested = str(name)
    info = {"requested": requested, "torch": torch.__version__, "torch_cuda": torch.version.cuda}

    if requested not in ("cpu", "auto") and not requested.startswith("cuda"):
        raise ValueError(f"device must be 'cpu', 'cuda', 'cuda:N' or 'auto', got {requested!r}")

    def cpu(warning=None):
        info.update(device="cpu", warning=warning) if warning else info.update(device="cpu")

        return torch.device("cpu"), info

    if requested == "cpu":
        return cpu()

    if not torch.cuda.is_available():
        return cpu(None if requested == "auto" else
                   f"device {requested!r} was requested but CUDA is not available (torch {torch.__version__}, "
                   f"built for CUDA {torch.version.cuda}); using CPU")

    dev = torch.device("cuda" if requested == "auto" else requested)

    try:
        torch.zeros(1, device=dev).add_(1).item()           # проверка, что для этой видеокарты есть ядра
    except Exception as e:
        return cpu(f"CUDA device {dev} is not usable with this PyTorch build ({type(e).__name__}: {e}); using CPU")

    major, minor = torch.cuda.get_device_capability(dev)
    info.update(device=str(dev), gpu=torch.cuda.get_device_name(dev), capability=f"{major}.{minor}",
                memory_gb=round(torch.cuda.get_device_properties(dev).total_memory / 2 ** 30, 1))

    return dev, info


def pick_device(name="cpu"):
    if isinstance(name, torch.device):
        return name

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"

    return torch.device(name)


def iterate(ds, batch_size, device, shuffle=False, generator=None):
    if hasattr(ds, "batches"):
        yield from ds.batches(batch_size, shuffle=shuffle, generator=generator)

        return

    for x, y, m in DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator):
        yield x.to(device), y.to(device), m.to(device)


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
    sums, n = {k: torch.zeros((), device=device) for k in ("mse", "psnr", "ssim")}, 0

    for x, y, m in iterate(dataset, batch_size, device):
        pred = model(x)
        sums["mse"] += mse_per_image(pred, y, m).sum()
        sums["psnr"] += psnr(pred, y, m).sum()
        sums["ssim"] += ssim(pred, y, m).sum()
        n += x.shape[0]

    model.train(was_training)

    if n == 0:
        raise ValueError("cannot evaluate on an empty dataset")

    return {**{k: v.item() / n for k, v in sums.items()}, "frames": n}


def train(model, train_ds, val_ds=None, *, epochs=20, batch_size=4, lr=1e-3, loss="mse",
          device="cpu", seed=0, keep_best=True, on_epoch=None, should_stop=None):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")

    masked_loss(torch.zeros(1, 3, 1, 1), torch.zeros(1, 3, 1, 1), torch.ones(1, 1, 1), loss)     # проверка имени лосса

    device = pick_device(device)
    model.to(device)
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, best, stopped = [], None, False

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total, count = torch.zeros((), device=device), 0                  # сумма потерь копится на устройстве: без .item() на каждом батче

        for x, y, m in iterate(train_ds, batch_size, device, shuffle=True, generator=generator):
            if should_stop is not None and should_stop():
                stopped = True
                break

            opt.zero_grad(set_to_none=True)
            batch_loss = masked_loss(model(x), y, m, loss)
            batch_loss.backward()
            opt.step()
            total += batch_loss.detach() * x.shape[0]
            count += x.shape[0]

        if count == 0:
            break

        rec = {"epoch": epoch, "train_loss": total.item() / count}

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
