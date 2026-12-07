"""Тест этапа 1 ML Service: признаки, клиент Storage, датасет, сеть.
Запуск из корня репозитория:  python services/ml-service/tests/test_stage1.py
Нужны numpy, httpx и torch. Тестовые кадры создаёт scripts/generate_dataset.py (маленькие, 32x32)."""
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "ml-service"))

tmp = Path(tempfile.mkdtemp())
data = tmp / "data"
gen = subprocess.run(
    [sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--out", str(data),
     "--scenes", "4", "--frames-per-scene", "2", "--size", "32", "--preview", ""],
    capture_output=True, text=True,
)

if gen.returncode != 0:
    sys.exit(f"generate_dataset.py failed (exit code {gen.returncode}):\n{gen.stdout}\n{gen.stderr}")

from app import features as F  # noqa: E402
from app.storage_client import StorageClient, StorageError  # noqa: E402

files = sorted(data.glob("*.npz"))
assert len(files) == 8
GROUPS, BANDS = list(F.GROUPS), 4

# ---------------------------------------------------------------- признаки
names = F.channel_names(GROUPS, BANDS)
n_ch = F.num_channels(GROUPS, BANDS)
assert n_ch == len(names) == len(set(names)) == 3 + 3 + 7 + 3 + (2 + 4 * BANDS) + 3 + 1
idx = {n: i for i, n in enumerate(names)}

corr_a, corr_b = [], []

for f in files:
    raw = F.load_raw(f)
    x, y, hit = F.build_features(raw, GROUPS, BANDS)
    assert x.shape == (n_ch, 32, 32) and x.dtype == np.float32
    assert y.shape == (3, 32, 32) and y.dtype == np.float32 and hit.shape == (32, 32) and hit.dtype == bool
    assert np.isfinite(x).all() and np.isfinite(y).all() and 0 <= y.min() and y.max() <= 1
    assert hit.any()
    assert (x[:, ~hit] == 0).all()                                    # вне геометрии признаки нулевые

    def vec(prefix):
        return np.stack([x[idx[f"{prefix}_{a}"]] for a in "xyz"])

    for p in ("normal", "view", "light_dir"):
        assert np.abs(np.linalg.norm(vec(p), axis=0)[hit] - 1).max() < 3e-3, p

    onehot = sum(x[idx[f"mat_{m}"]] for m in F.MATERIAL_NAMES)
    assert (onehot[hit] == 1).all()
    assert np.abs(x[[idx[n] for n in names if n.startswith(("sin_", "cos_"))]]).max() <= 1.0
    assert np.allclose(x[idx["u"]][hit], raw["uv"][..., 0].astype(np.float32)[hit] * F.UV_SCALE, atol=1e-6)

    # физическая проверка: чем больше n·l (с затуханием), тем ярче пиксель
    ndl = np.clip((vec("normal") * vec("light_dir")).sum(0), 0, None) * x[idx["light_atten"]]
    corr_a.append(ndl[hit])
    corr_b.append(y.mean(0)[hit])

corr = np.corrcoef(np.concatenate(corr_a), np.concatenate(corr_b))[0, 1]
assert corr > 0.5, corr

# подмножества групп: порядок не важен, неизвестные группы отвергаются
raw = F.load_raw(files[0])
x1, _, _ = F.build_features(raw, ["material", "normal"], BANDS)
x2, _, _ = F.build_features(raw, ["normal", "material"], BANDS)
assert x1.shape[0] == 6 == F.num_channels(["normal", "material"], BANDS) and np.array_equal(x1, x2)
assert F.channel_names(["material", "normal"], BANDS) == [f"normal_{a}" for a in "xyz"] + [f"mat_{m}" for m in F.MATERIAL_NAMES]
for bad in ([], ["nope"], ["normal", "nope"]):
    try:
        F.build_features(raw, bad, BANDS)
        raise AssertionError(bad)
    except ValueError:
        pass

# ---------------------------------------------------------------- клиент Storage (заглушка на MockTransport)
records = []

for i, f in enumerate(files):
    with np.load(f) as z:
        records.append({"id": i + 1, "split": str(z["split"]), "gbuffer_path": f"frames/{f.name}"})

train = [r for r in records if r["split"] == "train"]
assert len(train) == 4


class FakeStorage:
    def __init__(self):
        self.blobs = {f"frames/{f.name}": f.read_bytes() for f in files}
        self.downloads = []
        self.fail = None

    def __call__(self, req):
        path, q = req.url.path, dict(req.url.params)

        if self.fail:
            return httpx.Response(self.fail, json={"detail": "boom"})

        if path in ("/frames", "/files"):
            rows = records if path == "/frames" else [
                {"path": p, "size_bytes": len(b)} for p, b in sorted(self.blobs.items())]
            rows = [r for r in rows if q.get("split") in (None, r.get("split"))]
            off, lim = int(q["offset"]), int(q["limit"])

            return httpx.Response(200, json={"items": rows[off:off + lim], "total": len(rows)})

        if path.startswith("/files/") and path[len("/files/"):] in self.blobs:
            self.downloads.append(path)

            return httpx.Response(200, content=self.blobs[path[len("/files/"):]])

        return httpx.Response(404, json={"detail": "not found"})


fake = FakeStorage()
client = StorageClient("http://storage:8000", page_size=3, transport=httpx.MockTransport(fake))   # страница меньше списка
cache = tmp / "cache"

got = client.fetch_frames("train", cache)
assert [fr["id"] for _, fr in got] == [r["id"] for r in train] and len(fake.downloads) == 4
assert all(p.is_file() and p.read_bytes() == fake.blobs[fr["gbuffer_path"]] for p, fr in got)
assert not list(cache.rglob("*.part"))

client.fetch_frames("train", cache)
assert len(fake.downloads) == 4                                        # второй раз всё из кэша

fake.blobs[train[0]["gbuffer_path"]] += b"x"                           # файл в Storage изменился (другой размер)
client.fetch_frames("train", cache)
assert len(fake.downloads) == 5

assert len(client.fetch_frames("train", cache, max_frames=2)) == 2
assert len(client.fetch_frames("val", cache)) == 2 and len(client.list_frames()) == 8

fake.fail = 500
try:
    client.fetch_frames("test", cache)
    raise AssertionError("expected StorageError")
except StorageError:
    pass
fake.fail = None

records.append({"id": 99, "split": "test", "gbuffer_path": "frames/missing.npz"})   # запись есть, файла нет
try:
    client.fetch_frames("test", cache)
    raise AssertionError("expected StorageError")
except StorageError as e:
    assert "missing" in str(e)
records.pop()

# ---------------------------------------------------------------- датасет и сеть (нужен torch)
try:
    import torch
except ImportError:
    print("WARNING: torch is not installed, dataset and network checks skipped")
    print("ALL OK (without torch)")
    sys.exit(0)

from torch.utils.data import DataLoader  # noqa: E402

from app.datasets import FrameDataset  # noqa: E402
from app.nets import build_model, count_parameters, describe  # noqa: E402

ds = FrameDataset(files, GROUPS, BANDS)
assert len(ds) == 8
x, y, m = ds[0]
assert x.shape == (n_ch, 32, 32) and x.dtype == torch.float32 and y.shape == (3, 32, 32) and m.dtype == torch.bool
assert torch.equal(ds[0][0], x)                                        # повторное чтение (из кэша) даёт то же
xb, yb, mb = next(iter(DataLoader(ds, batch_size=4)))
assert xb.shape == (4, n_ch, 32, 32) and yb.shape == (4, 3, 32, 32) and mb.shape == (4, 32, 32)

model = build_model("mlp", n_ch, {"hidden": 16, "layers": 3})
expected = (n_ch * 16 + 16) + (16 * 16 + 16) + (16 * 3 + 3)
assert count_parameters(model) == expected
out = model(torch.randn(2, n_ch, 32, 32))
assert out.shape == (2, 3, 32, 32) and 0 <= out.min() and out.max() <= 1
out.mean().backward()
assert all(p.grad is not None for p in model.parameters())

d = describe(model, "mlp", n_ch, {"hidden": 16, "layers": 3})
assert d["parameters"] == expected and d["in_channels"] == n_ch and len(d["layers"]) >= 5

with torch.no_grad():                                                  # пиксели независимы друг от друга
    inp = torch.randn(1, n_ch, 8, 8)
    base = model(inp)
    inp2 = inp.clone()
    inp2[:, :, 3, 4] += 1
    changed = (model(inp2) - base).abs().sum(1)[0] > 1e-6
    assert changed.sum() == 1 and changed[3, 4]

for bad in (("nope", n_ch, None), ("mlp", n_ch, {"layers": 1})):
    try:
        build_model(*bad)
        raise AssertionError(bad)
    except ValueError:
        pass

print("ALL OK")
