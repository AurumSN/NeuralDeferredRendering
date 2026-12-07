"""Stage 3 test: model registry (versions, weights in Storage, loading, failures).
Run from the repository root:  python services/ml-service/tests/test_stage3.py
Needs numpy, httpx and torch. Storage is replaced by an in-memory fake with the same contract."""
import sys
import tempfile
from pathlib import Path

import httpx
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "ml-service"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.features import GROUPS  # noqa: E402
from app.nets import new_model  # noqa: E402
from app.registry import ModelNotFound, ModelNotReady, ModelRegistry, summarize, weights_path  # noqa: E402
from app.storage_client import StorageClient, StorageError  # noqa: E402
from fake_storage import FakeStorage  # noqa: E402


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as e:
        return e

    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


fake = FakeStorage()
cache = Path(tempfile.mkdtemp()) / "cache"
reg = ModelRegistry(StorageClient("http://storage:8000", page_size=2, transport=httpx.MockTransport(fake)), cache)
groups, bands = list(GROUPS), 4


def make(seed):
    torch.manual_seed(seed)

    return new_model("mlp", groups, bands, {"hidden": 8, "layers": 3})


# ---------------------------------------------------------------- registration and versions
m1, spec = make(1)
hist = [{"epoch": 1, "train_loss": 0.5}]
rec = reg.register("shader", m1, spec, metrics={"val": {"psnr": 21.4}}, history=hist)
assert rec["version"] == 1 and rec["name"] == "shader" and rec["kind"] == "mlp"
assert rec["weights_path"] == weights_path("shader", 1) == "models/shader/v1/model.pt"
assert rec["weights_path"] in fake.files and not any(p.endswith(".part") for p in fake.files)
assert rec["metrics"]["spec"] == spec and rec["metrics"]["val"] == {"psnr": 21.4}

m2, _ = make(2)
rec2 = reg.register("shader", m2, spec, kind="custom")
assert rec2["version"] == 2 and rec2["kind"] == "custom" and rec2["id"] != rec["id"]
other = reg.register("other-model", m1, spec)
assert other["version"] == 1                                              # versions are per name
assert reg.latest("shader")["version"] == 2 and reg.latest("nope") is None
assert [r["version"] for r in reg.list(name="shader")] == [1, 2]
assert len(reg.list()) == 3 and len(reg.list(kind="custom")) == 1         # pagination (page size 2) and filters

assert reg.resolve(model_id=rec["id"])["version"] == 1
assert reg.resolve(name="shader")["version"] == 2
raises(ModelNotFound, reg.resolve, name="nope")
raises(ModelNotFound, reg.get, 99999)
raises(ValueError, reg.resolve)
raises(ValueError, reg.resolve, model_id=1, name="x")

for bad in ("", "a b", "../x", "a/b", "x" * 65):
    raises(ValueError, reg.register, bad, m1, spec)

# ---------------------------------------------------------------- loading
loaded, spec_l, extra = reg.load(rec)
assert spec_l == spec and extra["history"] == hist and extra["metrics"] == {"val": {"psnr": 21.4}}
assert not loaded.training
x = torch.randn(1, spec["in_channels"], 16, 16)
with torch.no_grad():
    assert torch.equal(loaded(x), m1.eval()(x))                           # identical outputs after the round trip
    assert not torch.equal(reg.load(rec2)[0](x), loaded(x))               # versions are really different models
assert (cache / rec["weights_path"]).is_file()

before = fake.downloads
reg.load(rec)
assert fake.downloads == before                                           # second load comes from the cache
good = fake.files[rec["weights_path"]]
fake.files[rec["weights_path"]] = b"not a checkpoint"                      # file in Storage changed (size differs)
raises(ValueError, reg.load, rec)                                         # re-downloaded, but it is no longer a valid checkpoint
assert fake.downloads == before + 1
fake.files[rec["weights_path"]] = good                                    # restore
reg.load(rec)

pending = reg._reserve("pending", "mlp", {"spec": spec})                  # reserved, weights not uploaded yet
raises(ModelNotReady, reg.load, pending)
assert summarize(pending)["ready"] is False

# ---------------------------------------------------------------- metrics and summary
upd = reg.update_metrics(rec["id"], {"test": {"psnr": 20.9}})
assert upd["metrics"]["spec"] == spec and upd["metrics"]["val"] == {"psnr": 21.4} and upd["metrics"]["test"] == {"psnr": 20.9}
s = summarize(reg.get(rec["id"]))
assert s["ready"] and s["spec"] == spec and "spec" not in s["metrics"] and set(s["metrics"]) == {"val", "test"}
assert {"id", "name", "version", "kind", "ready", "created_at"} <= set(s)
raises(ModelNotFound, reg.update_metrics, 99999, {})

# ---------------------------------------------------------------- failures
fake.fail_put = True
n_models, n_files = len(fake.models), len(fake.files)
raises(StorageError, reg.register, "fragile", m1, spec)
assert len(fake.models) == n_models and len(fake.files) == n_files        # reservation was released
fake.fail_put = False
assert reg.register("fragile", m1, spec)["version"] == 1                  # and the version number is free again

fake.race_once = True                                                     # someone else takes version 3 first
assert reg.register("shader", m1, spec)["version"] == 4
assert sorted(r["version"] for r in reg.list(name="shader")) == [1, 2, 3, 4]

# ---------------------------------------------------------------- deletion
n_models = len(fake.models)
reg.delete(rec2["id"])
assert len(fake.models) == n_models - 1 and rec2["weights_path"] not in fake.files
raises(ModelNotFound, reg.delete, rec2["id"])
assert reg.latest("shader")["version"] == 4

print("ALL OK")
