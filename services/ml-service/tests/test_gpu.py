"""GPU stage test: device selection, cached features, equivalence with the lazy dataset.
Run from the repository root:  python services/ml-service/tests/test_gpu.py
Runs on CPU-only machines; CUDA-specific checks run only if a usable GPU is present."""
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "ml-service"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

tmp = Path(tempfile.mkdtemp())
data = tmp / "data"
gen = subprocess.run(
    [sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--out", str(data),
     "--scenes", "4", "--frames-per-scene", "2", "--size", "32", "--preview", ""],
    capture_output=True, text=True,
)

if gen.returncode != 0:
    sys.exit(f"generate_dataset.py failed (exit code {gen.returncode}):\n{gen.stdout}\n{gen.stderr}")

from app.datasets import CachedFrames, FrameDataset, estimate_cache_bytes  # noqa: E402
from app.features import GROUPS  # noqa: E402
from app.nets import new_model  # noqa: E402
from app.training import evaluate, resolve_device, train  # noqa: E402

paths = sorted(data.rglob("*.npz"))
assert len(paths) == 8, paths


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True

    raise AssertionError(f"did not raise {exc.__name__}")


# ---------------------------------------------------------------- resolve_device
dev, info = resolve_device("cpu")
assert dev.type == "cpu" and info["device"] == "cpu" and "warning" not in info

dev, info = resolve_device("auto")
assert dev.type in ("cpu", "cuda") and "warning" not in info                # auto never warns

raises(ValueError, resolve_device, "tpu")

if not torch.cuda.is_available():
    dev, info = resolve_device("cuda")                                      # asked for GPU, none present -> CPU + warning
    assert dev.type == "cpu" and "not available" in info["warning"], info
else:
    dev, info = resolve_device("cuda")
    assert dev.type == "cuda" and info["gpu"] and info["capability"] and info["memory_gb"] > 0, info

# ---------------------------------------------------------------- CachedFrames == FrameDataset
lazy = FrameDataset(paths, GROUPS, 4)
cached = CachedFrames(paths, GROUPS, 4, device="cpu")
assert len(cached) == len(lazy) == 8
assert cached.x.shape[:2] == (8, lazy[0][0].shape[0]) and cached.m.dtype == torch.bool

for i in range(len(lazy)):
    xl, yl, ml = lazy[i]
    xc, yc, mc = cached[i]
    assert torch.equal(xl, xc) and torch.equal(yl, yc) and torch.equal(ml, mc)

assert cached.nbytes == estimate_cache_bytes(paths, GROUPS, 4)
assert estimate_cache_bytes([], GROUPS, 4) == 0

# batches: same shuffle order as DataLoader, last batch is smaller, every frame exactly once
from torch.utils.data import DataLoader  # noqa: E402

ref = [x for x, _, _ in DataLoader(lazy, batch_size=3, shuffle=True, generator=torch.Generator().manual_seed(5))]
got = [x for x, _, _ in cached.batches(3, shuffle=True, generator=torch.Generator().manual_seed(5))]
assert [b.shape[0] for b in got] == [3, 3, 2] and all(torch.equal(a, b) for a, b in zip(ref, got))

# ---------------------------------------------------------------- training gives the same result with both datasets
results = []

for ds in (lazy, cached):
    torch.manual_seed(0)
    model, _ = new_model("mlp", GROUPS, 4, {"hidden": 16, "layers": 2})
    res = train(model, ds, ds, epochs=3, batch_size=3, lr=1e-3, device="cpu", seed=1)
    results.append((res["history"], {k: v.clone() for k, v in model.state_dict().items()}))

# the first epoch is identical; later epochs use another (still seeded) order, so only closeness is checked
a, b = results[0][0][0], results[1][0][0]
assert abs(a["train_loss"] - b["train_loss"]) < 1e-6 and abs(a["val_psnr"] - b["val_psnr"]) < 1e-4, (a, b)
assert abs(results[0][0][-1]["val_psnr"] - results[1][0][-1]["val_psnr"]) < 0.5

# the same seed gives the same result twice with the cached dataset
torch.manual_seed(0)
model2, _ = new_model("mlp", GROUPS, 4, {"hidden": 16, "layers": 2})
train(model2, cached, cached, epochs=3, batch_size=3, lr=1e-3, device="cpu", seed=1)
assert all(torch.equal(results[1][1][k], v) for k, v in model2.state_dict().items())
m1 = evaluate(model, lazy, 3, "cpu")
m2 = evaluate(model, cached, 3, "cpu")
assert abs(m1["psnr"] - m2["psnr"]) < 1e-4 and m1["frames"] == m2["frames"] == 8

# ---------------------------------------------------------------- mixed resolutions are rejected, not silently broken
small = tmp / "small"
subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--out", str(small), "--scenes", "2",
                "--frames-per-scene", "1", "--size", "16", "--preview", ""], capture_output=True, check=True)
mixed = paths[:1] + sorted(small.rglob("*.npz"))[:1]
raises(ValueError, CachedFrames, mixed, GROUPS, 4)

# ---------------------------------------------------------------- make_dataset: budget decides cached vs lazy
from app.trainer import make_dataset  # noqa: E402


class Store:
    def fetch_frames(self, split, cache_dir, max_frames=None):
        return [(p, {"id": i}) for i, p in enumerate(paths[:max_frames])]


spec = {"groups": list(GROUPS), "fourier_bands": 4}
ds, _ = make_dataset(Store(), "train", tmp, spec, None, torch.device("cpu"), 1.0)
assert isinstance(ds, CachedFrames) and len(ds) == 8
ds, _ = make_dataset(Store(), "train", tmp, spec, 3, torch.device("cpu"), 1.0)
assert isinstance(ds, CachedFrames) and len(ds) == 3
ds, _ = make_dataset(Store(), "train", tmp, spec, None, torch.device("cpu"), 0.0)             # 0 = cache switched off
assert isinstance(ds, FrameDataset)
ds, _ = make_dataset(Store(), "train", tmp, spec, None, torch.device("cpu"), 1e-6)            # does not fit -> lazy
assert isinstance(ds, FrameDataset)

# ---------------------------------------------------------------- CUDA (only with a real GPU)
if torch.cuda.is_available() and resolve_device("cuda")[0].type == "cuda":
    g = torch.device("cuda")
    cg = CachedFrames(paths, GROUPS, 4, device=g)
    assert cg.x.is_cuda and cg.m.is_cuda
    torch.manual_seed(0)
    model, _ = new_model("mlp", GROUPS, 4, {"hidden": 16, "layers": 2})
    res = train(model, cg, cg, epochs=2, batch_size=3, device=g, seed=1)
    assert len(res["history"]) == 2 and next(model.parameters()).is_cuda
    print("CUDA checks passed on", torch.cuda.get_device_name(g))
else:
    print("no usable CUDA device: GPU-only checks skipped")

print("ALL OK")
