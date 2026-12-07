"""Stage 4 test: ML Service REST API (train job, cancel, models, predict, evaluate, errors).
Run from the repository root:  python services/ml-service/tests/test_stage4.py
Needs numpy, httpx, fastapi and torch. Storage is replaced by an in-memory fake."""
import base64
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "ml-service"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

tmp = Path(tempfile.mkdtemp())
data = tmp / "data"
gen = subprocess.run(
    [sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--out", str(data),
     "--scenes", "10", "--frames-per-scene", "2", "--size", "32", "--preview", ""],
    capture_output=True, text=True,
)

if gen.returncode != 0:
    sys.exit(f"generate_dataset.py failed (exit code {gen.returncode}):\n{gen.stdout}\n{gen.stderr}")

from app.api import create_app  # noqa: E402
from app.storage_client import StorageClient  # noqa: E402
from fake_storage import FakeStorage  # noqa: E402

fake = FakeStorage()
fake.load_dataset(data)
splits = {s: sum(f["split"] == s for f in fake.frames) for s in ("train", "val", "test")}
assert all(splits.values()), splits

cfg = {"service_name": "ml-service", "cache_dir": str(tmp / "cache"),
       "features": {"groups": ["normal", "light", "material"], "fourier_bands": 2},
       "model_defaults": {"arch": "mlp", "params": {"hidden": 8, "layers": 3}},
       "training": {"epochs": 2, "batch_size": 4, "lr": 0.01, "loss": "mse", "device": "cpu", "seed": 0}}
storage = StorageClient("http://storage:8000", page_size=7, transport=httpx.MockTransport(fake))
client = TestClient(create_app(cfg, logging.getLogger("test"), storage), raise_server_exceptions=False)


def wait(job_id, timeout=120):
    t0 = time.time()

    while time.time() - t0 < timeout:
        j = client.get(f"/jobs/{job_id}").json()

        if j["status"] not in ("queued", "running"):
            return j

        time.sleep(0.1)

    raise AssertionError("job timeout")


# ---------------------------------------------------------------- service
r = client.get("/health")
assert r.status_code == 200 and r.json()["status"] == "ok"
info = client.get("/info").json()
assert "mlp" in info["architectures"] and info["defaults"]["epochs"] == 2 and info["defaults"]["groups"] == ["normal", "light", "material"]
s = client.get("/summary").json()
assert s["models"]["total"] == 0 and s["jobs"] == {}

# ---------------------------------------------------------------- training job
r = client.post("/train", json={"name": "base"})
assert r.status_code == 202, r.text
job = r.json()
assert job["status"] in ("queued", "running") and job["request"]["epochs"] == 2 and job["request"]["params"] == {"hidden": 8, "layers": 3}

r = client.post("/train", json={"name": "second"})                           # only one job at a time
assert r.status_code == 409, r.text

done = wait(job["id"])
assert done["status"] == "done", done
assert done["epoch"] == 2 and len(done["history"]) == 2 and done["finished_at"] >= done["started_at"]
res = done["result"]
assert res["name"] == "base" and res["version"] == 1
assert set(res["metrics"]) >= {"val", "test", "best_epoch", "train_config", "frames"} and res["metrics"]["val"]["psnr"] > 5
assert res["metrics"]["frames"] == {"train": splits["train"], "val": splits["val"]}

m = client.get(f"/models/{res['model_id']}").json()
assert m["ready"] and m["version"] == 1 and m["spec"]["groups"] == ["normal", "light", "material"] and m["kind"] == "mlp"
assert "spec" not in m["metrics"]

done2 = wait(client.post("/train", json={"name": "base", "epochs": 1, "groups": ["material", "normal"],
                                         "loss": "l1"}).json()["id"])
assert done2["status"] == "done" and done2["result"]["version"] == 2
assert client.get(f"/models/{done2['result']['model_id']}").json()["spec"]["groups"] == ["normal", "material"]

items = client.get("/models", params={"name": "base"}).json()["items"]
assert [i["version"] for i in items] == [1, 2]
s = client.get("/summary").json()
assert s["models"]["total"] == 2 and s["models"]["names"] == 1 and s["models"]["latest"][0]["version"] == 2 and s["jobs"] == {"done": 2}
assert len(client.get("/jobs").json()["items"]) == 2

# ---------------------------------------------------------------- cancel
cj = client.post("/train", json={"name": "slow", "epochs": 1000}).json()
time.sleep(0.5)
assert client.post(f"/jobs/{cj['id']}/cancel").status_code == 200
cd = wait(cj["id"])
assert cd["status"] == "cancelled" and cd["epoch"] < 1000, cd["status"]
assert client.get("/models", params={"name": "slow"}).json()["items"] == []         # a cancelled run is not registered
assert client.post("/jobs/nope/cancel").status_code == 404 and client.get("/jobs/nope").status_code == 404

# ---------------------------------------------------------------- predict / evaluate
frame = next(f for f in fake.frames if f["split"] == "test")
r = client.post("/predict", json={"name": "base", "frame_id": frame["id"], "include_images": True})
assert r.status_code == 200, r.text
p = r.json()
assert p["model"]["version"] == 2 and p["size"] == [32, 32] and p["frame"]["split"] == "test"
assert 0 <= p["metrics"]["mse"] < 1 and p["metrics"]["psnr"] > 5 and -1 <= p["metrics"]["ssim"] <= 1
for k in ("prediction_png", "target_png"):
    png = base64.b64decode(p["images"][k])
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and int.from_bytes(png[16:20], "big") == 32

p1 = client.post("/predict", json={"model_id": res["model_id"], "frame_id": frame["id"]}).json()
assert p1["model"]["version"] == 1 and "images" not in p1

r = client.post("/evaluate", json={"model_id": res["model_id"], "split": "val", "save": True})
assert r.status_code == 200 and r.json()["metrics"]["frames"] == splits["val"]
assert "eval_val" in client.get(f"/models/{res['model_id']}").json()["metrics"]
assert client.get(f"/models/{res['model_id']}").json()["spec"]["arch"] == "mlp"       # spec survives update_metrics

# ---------------------------------------------------------------- errors
cases = [
    (client.post("/train", json={}), 422),                                                 # name is required
    (client.post("/train", json={"name": "bad name"}), 422),
    (client.post("/train", json={"name": "x", "arch": "nope"}), 422),
    (client.post("/train", json={"name": "x", "groups": ["nope"]}), 422),
    (client.post("/train", json={"name": "x", "params": {"layers": 1}}), 422),
    (client.post("/train", json={"name": "x", "params": {"bogus": 1}}), 422),
    (client.post("/train", json={"name": "x", "epochs": 0}), 422),
    (client.post("/train", json={"name": "x", "loss": "huber"}), 422),
    (client.post("/predict", json={"frame_id": 1}), 422),                                  # no model reference
    (client.post("/predict", json={"model_id": 1, "name": "base", "frame_id": 1}), 422),   # two references
    (client.post("/predict", json={"model_id": 99999, "frame_id": 1}), 404),
    (client.post("/predict", json={"name": "nope", "frame_id": 1}), 404),
    (client.post("/predict", json={"name": "base", "frame_id": 99999}), 404),
    (client.post("/evaluate", json={"name": "base", "split": "bogus"}), 422),
    (client.get("/models/99999"), 404),
    (client.delete("/models/99999"), 404),
]

for resp, code in cases:
    assert resp.status_code == code, (resp.request.url, resp.status_code, resp.text)
    assert "detail" in resp.json()

pend = fake.add({"name": "pending", "version": 1, "kind": "mlp", "metrics": {}})            # reserved, no weights
r = client.post("/predict", json={"model_id": pend["id"], "frame_id": frame["id"]})
assert r.status_code == 409, r.text

fake.frames[:] = [f for f in fake.frames if f["split"] != "train"]                         # no training data
fj = wait(client.post("/train", json={"name": "empty"}).json()["id"])
assert fj["status"] == "failed" and "train" in fj["error"], fj

# Storage failure -> 502 for requests, 503 for /health
broken = TestClient(create_app(cfg, logging.getLogger("test"), StorageClient(
    "http://storage:8000", transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down"))))),
    raise_server_exceptions=False)
assert broken.get("/health").status_code == 503
assert broken.get("/models").status_code == 502 and broken.get("/summary").status_code == 502

# ---------------------------------------------------------------- deletion
n_files = len(fake.files)
assert client.delete(f"/models/{done2['result']['model_id']}").status_code == 204
assert len(fake.files) == n_files - 1
assert client.get(f"/models/{done2['result']['model_id']}").status_code == 404
assert client.post("/predict", json={"name": "base", "frame_id": frame["id"]}).json()["model"]["version"] == 1

print("ALL OK")
