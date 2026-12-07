"""Test of the ML scenarios (train, render, ablation, report) with fake Storage and ML Service (httpx.MockTransport).
Run: cd services/web-master && PYTHONPATH=. python tests/test_ml_scenarios.py
(needs fastapi, httpx, pyyaml; running services are not required)."""
import json
import os
import re
import tempfile
import time
from pathlib import Path

import httpx
import yaml

tmp = Path(tempfile.mkdtemp())
yaml.safe_dump(
    {
        "service_name": "web-master", "port": 8000, "log_file": str(tmp / "w.log"),
        "services": {
            "collector": "http://collector:8000", "storage": "http://storage:8000",
            "ml-service": "http://ml-service:8000", "visualization": "http://visualization:8050",
        },
        "http": {"connect_timeout_sec": 1, "read_timeout_sec": 5},
        "scenarios": {"poll_interval_sec": 0.01, "job_timeout_sec": 5},
    },
    open(tmp / "w.yaml", "w"),
)
os.environ["CONFIG_PATH"] = str(tmp / "w.yaml")

from fastapi.testclient import TestClient  # noqa: E402

from app import clients, ml_scenarios  # noqa: E402
from app.main import app  # noqa: E402

ALL = ["normal", "view", "light", "material", "uv", "position", "depth"]


class Fake:
    def __init__(self):
        self.experiments, self.jobs, self.models, self.requests = [], {}, {}, []
        self.busy_once = False           # first POST /train answers 409 (ML Service is busy)
        self.fail_label = None           # model name whose job ends as "failed"
        self.ml_down = False
        self.job_polls = 2               # a job needs this many polls to finish

    def __call__(self, req):
        if req.url.host == "ml-service" and self.ml_down:
            raise httpx.ConnectError("down", request=req)

        handler = {"storage": self.storage, "ml-service": self.ml}[req.url.host]
        body = json.loads(req.content) if req.content else None

        return handler(req.method, req.url.path, body)

    def storage(self, method, path, body):
        if path == "/experiments" and method == "POST":
            row = {"id": len(self.experiments) + 1, "created_at": "2026-12-07T12:00:00Z", **body}
            self.experiments.append(row)

            return httpx.Response(201, json=row)

        m = re.fullmatch(r"/experiments/(\d+)", path)

        if m:
            if int(m[1]) > len(self.experiments):
                return httpx.Response(404, json={"detail": "not found"})

            row = self.experiments[int(m[1]) - 1]

            if method == "PATCH":
                row.update(body)

            return httpx.Response(200, json=row)

        return httpx.Response(404, json={"detail": "no route"})

    def ml(self, method, path, body):
        if path == "/info":
            return httpx.Response(200, json={"groups": ALL})

        if path == "/train":
            self.requests.append(body)

            if self.busy_once:
                self.busy_once = False

                return httpx.Response(409, json={"detail": "job is still running"})

            if body["name"] == "bad":
                return httpx.Response(422, json={"detail": "unknown architecture"})

            jid = f"job{len(self.jobs) + 1}"
            self.jobs[jid] = {"id": jid, "req": body, "polls": 0}

            return httpx.Response(202, json={"id": jid, "status": "queued"})

        m = re.fullmatch(r"/jobs/(\w+)(/cancel)?", path)

        if m:
            if m[1] not in self.jobs:
                return httpx.Response(404, json={"detail": "job not found"})

            job = self.jobs[m[1]]

            if m[2]:
                job["cancelled"] = True

                return httpx.Response(200, json={})

            job["polls"] += 1
            req, n = job["req"], len(job["req"].get("groups", ALL))

            if job["polls"] < self.job_polls:
                return httpx.Response(200, json={"id": m[1], "status": "running", "epoch": 1, "epochs": 3,
                                                 "history": [{"epoch": 1, "train_loss": 0.3}], "result": None, "error": None})

            if req["name"] == self.fail_label:
                return httpx.Response(200, json={"id": m[1], "status": "failed", "epoch": 1, "epochs": 3,
                                                 "history": [], "result": None, "error": "RuntimeError: boom"})

            mid = len(self.models) + 1
            self.models[mid] = {"id": mid, "spec": {"in_channels": n * 3}}
            psnr = 10.0 + n                                           # more groups -> better, deterministic
            metrics = {"best_epoch": 3, "val": {"psnr": psnr, "ssim": 0.5, "mse": 0.01, "frames": 4},
                       "test": {"psnr": psnr - 0.5, "ssim": 0.4, "mse": 0.02, "frames": 4}}

            return httpx.Response(200, json={"id": m[1], "status": "done", "epoch": 3, "epochs": 3,
                                             "history": [{"epoch": 3, "train_loss": 0.1}], "error": None,
                                             "result": {"model_id": mid, "name": req["name"], "version": 1, "metrics": metrics}})

        if path == "/models":
            return httpx.Response(200, json={"items": [{"id": k, **v} for k, v in self.models.items()]})

        m = re.fullmatch(r"/models/(\d+)", path)

        if m and int(m[1]) not in self.models and method == "GET":
            return httpx.Response(404, json={"detail": "model not found"})

        if m and int(m[1]) in self.models:
            return httpx.Response(200, json=self.models[int(m[1])])

        if path == "/predict":
            if body.get("name") == "ghost":
                return httpx.Response(404, json={"detail": "no model named 'ghost'"})

            return httpx.Response(200, json={"model": {"id": 1, "name": "m", "version": 1}, "frame": {"id": body["frame_id"]},
                                             "size": [32, 32], "metrics": {"mse": 0.01, "psnr": 20.0, "ssim": 0.7},
                                             "images": {"prediction_png": "AAAA", "target_png": "BBBB"}})

        return httpx.Response(404, json={"detail": "no route"})


fake = Fake()
clients._transport = httpx.MockTransport(fake)
clients._clients.clear()
c = TestClient(app)


def wait_experiment(exp_id, timeout=10):
    t0 = time.time()

    while time.time() - t0 < timeout:
        exp = fake.experiments[exp_id - 1]

        if exp["status"] in ("done", "failed"):
            return exp

        time.sleep(0.02)

    raise AssertionError("experiment timeout")


# ---------------------------------------------------------------- train
r = c.post("/scenarios/train", json={"name": "base", "epochs": 3, "groups": ["normal", "material"]})
assert r.status_code == 202, r.text
tid = r.json()["experiment_id"]
assert fake.requests[-1] == {"name": "base", "epochs": 3, "groups": ["normal", "material"]}      # None fields are not forwarded
assert fake.experiments[tid - 1]["status"] == "running" and fake.experiments[tid - 1]["result"]["job_id"] == "job1"

s = c.get(f"/scenarios/train/{tid}").json()                                                        # first poll: still running
assert s["status"] == "running" and s["job"]["epoch"] == 1 and s["job"]["last"]["train_loss"] == 0.3

s = c.get(f"/scenarios/train/{tid}?wait_sec=5").json()
assert s["status"] == "done" and s["result"]["version"] == 1, s
exp = fake.experiments[tid - 1]
assert exp["status"] == "done" and exp["result"]["model_id"] == 1 and exp["result"]["job_id"] == "job1"
assert c.get(f"/scenarios/train/{tid}").json()["status"] == "done"                                # now answered from the stored record

fake.fail_label = "broken"
fid = c.post("/scenarios/train", json={"name": "broken"}).json()["experiment_id"]
s = c.get(f"/scenarios/train/{fid}?wait_sec=5").json()
assert s["status"] == "failed" and "boom" in s["result"]["error"] and fake.experiments[fid - 1]["status"] == "failed"
fake.fail_label = None

n = len(fake.experiments)
r = c.post("/scenarios/train", json={"name": "bad"})                                               # ML rejects -> 422 is forwarded
assert r.status_code == 422 and "architecture" in r.json()["detail"]
assert fake.experiments[n]["status"] == "failed"
assert c.post("/scenarios/train", json={}).status_code == 422
assert c.post("/scenarios/train", json={"name": "x y"}).status_code == 422
assert c.post("/scenarios/train", json={"name": "x", "bogus": 1}).status_code == 422
assert c.post("/scenarios/train", json={"name": "x", "loss": "huber"}).status_code == 422
assert c.get("/scenarios/train/9999").status_code == 404
assert c.get(f"/scenarios/train/{tid + 100}").status_code == 404

# ---------------------------------------------------------------- render
r = c.post("/scenarios/render", json={"name": "base", "frame_id": 7})
assert r.status_code == 200, r.text
out = r.json()
assert out["status"] == "done" and out["metrics"]["psnr"] == 20.0 and out["images"]["prediction_png"] == "AAAA"
exp = fake.experiments[out["experiment_id"] - 1]
assert exp["scenario"] == "render" and exp["status"] == "done" and "images" not in exp["result"]    # images are not stored
assert exp["params"] == {"name": "base", "frame_id": 7}

r = c.post("/scenarios/render", json={"name": "ghost", "frame_id": 1})
assert r.status_code == 404 and "ghost" in r.json()["detail"]
assert fake.experiments[-1]["status"] == "failed"
assert c.post("/scenarios/render", json={"frame_id": 1}).status_code == 422
assert c.post("/scenarios/render", json={"name": "a", "model_id": 1, "frame_id": 1}).status_code == 422
assert c.post("/scenarios/render", json={"name": "a"}).status_code == 422

# ---------------------------------------------------------------- ablation
fake.busy_once = True                                                                              # ML is busy for the first attempt
r = c.post("/scenarios/ablation", json={"epochs": 3, "groups": ["normal", "light", "material"]})
assert r.status_code == 202, r.text
aid = r.json()["experiment_id"]
assert r.json()["variants"] == ["abl-full", "abl-no-normal", "abl-no-light", "abl-no-material"]

r = c.post("/scenarios/ablation", json={})                                                         # only one at a time
assert r.status_code == 409, r.text

exp = wait_experiment(aid)
assert exp["status"] == "done", exp
vs = {v["label"]: v for v in exp["result"]["variants"]}
assert exp["result"]["finished"] == exp["result"]["total"] == 4
assert all(v["status"] == "done" for v in vs.values())
assert vs["full"]["groups"] == ["normal", "light", "material"] and vs["no-light"]["groups"] == ["normal", "material"]
assert vs["full"]["test"]["psnr"] == 12.5 and vs["no-light"]["test"]["psnr"] == 11.5 and vs["full"]["in_channels"] == 9
sent = [q for q in fake.requests if q["name"].startswith("abl-")]
assert len(sent) == 5 and all(q["epochs"] == 3 and "name_prefix" not in q for q in sent)           # 409 retry + 4 variants
assert sent[0]["name"] == sent[1]["name"] == "abl-full"

st = c.get(f"/scenarios/ablation/{aid}").json()
assert st["status"] == "done" and st["finished"] == 4 and st["params"]["groups"] == ["normal", "light", "material"]

# the next ablation may start now; one variant fails -> experiment failed, the rest are still produced
fake.fail_label = "x-no-light"
r = c.post("/scenarios/ablation", json={"name_prefix": "x", "groups": ["normal", "light"]})
assert r.status_code == 202
exp2 = wait_experiment(r.json()["experiment_id"])
vs2 = {v["label"]: v for v in exp2["result"]["variants"]}
assert exp2["status"] == "failed" and vs2["no-light"]["status"] == "failed" and "boom" in vs2["no-light"]["error"]
assert vs2["full"]["status"] == "done" and vs2["no-normal"]["status"] == "done"
fake.fail_label = None

assert c.post("/scenarios/ablation", json={"groups": ["nope"]}).status_code == 422
assert c.post("/scenarios/ablation", json={"name_prefix": "a b"}).status_code == 422
assert c.get("/scenarios/ablation/1").status_code == 404                                           # experiment 1 is a train run

# single group: nothing to drop, only the full variant
r = c.post("/scenarios/ablation", json={"name_prefix": "one", "groups": ["normal"]})
assert [v["label"] for v in wait_experiment(r.json()["experiment_id"])["result"]["variants"]] == ["full"]

# ---------------------------------------------------------------- report
r = c.get(f"/scenarios/report/{aid}")
assert r.status_code == 200 and r.headers["content-type"].startswith("text/html"), r.text
page = r.text
assert page.startswith("<!doctype html>") and "<svg" in page and "abl-" not in page.split("<h1>")[0]
assert all(f"<td>{label}</td>" in page for label in ("full", "no-normal", "no-light", "no-material"))
assert "-1.00" in page and "12.50" in page                                                          # delta and a test PSNR

j = c.get(f"/scenarios/report/{aid}?format=json").json()
rows = {r["label"]: r for r in j["rows"]}
assert j["status"] == "done" and j["progress"] == {"finished": 4, "total": 4}
assert rows["full"]["delta_psnr"] is None and abs(rows["no-light"]["delta_psnr"] + 1.0) < 1e-9 and rows["full"]["metric_split"] == "test"

jt = c.get(f"/scenarios/report/{tid}?format=json").json()                                          # a train run has a report too
assert jt["scenario"] == "train" and len(jt["rows"]) == 1 and jt["rows"][0]["label"] == "base" and jt["rows"][0]["psnr"] == 11.5

# failed variants and special characters in text are shown, escaped
fx = c.get(f"/scenarios/report/{exp2['id']}").text
assert "boom" in fx and "failed" in fx
fake.experiments.append({"id": len(fake.experiments) + 1, "scenario": "train", "status": "failed", "created_at": None,
                         "params": {"name": "<b>x</b>"}, "result": {"error": "<script>alert(1)</script>"}})
page = c.get(f"/scenarios/report/{len(fake.experiments)}").text
assert "<script>" not in page and "&lt;script&gt;" in page and "&lt;b&gt;x&lt;/b&gt;" in page

assert c.get("/scenarios/report/9999").status_code == 404
assert c.get(f"/scenarios/report/{out['experiment_id']}").status_code == 404                       # render runs have no report
assert c.get(f"/scenarios/report/{aid}?format=pdf").status_code == 422

# ---------------------------------------------------------------- models are visible through the gateway
lst = c.get("/models").json()["items"]
assert len(lst) == len(fake.models) >= 4
assert c.get(f"/models/{lst[0]['id']}").json()["spec"]["in_channels"] == lst[0]["spec"]["in_channels"]
assert c.get("/models/99999").status_code == 404

# ---------------------------------------------------------------- a dropped connection on GET is retried, POST is not
flaky = {"GET": 2, "POST": 1}                                       # failures before the first success
orig_ml = fake.ml


def flaky_ml(method, path, body):
    if flaky.get(method, 0) > 0 and path in ("/models", "/predict"):
        flaky[method] -= 1

        raise httpx.ReadError("connection dropped")

    return orig_ml(method, path, body)


fake.ml = flaky_ml
assert c.get("/models").status_code == 200 and flaky["GET"] == 0   # two drops, third attempt succeeds
r = c.post("/scenarios/render", json={"name": "base", "frame_id": 1})
assert r.status_code == 502 and "ReadError" in r.json()["detail"]    # POST is not repeated automatically
fake.ml = orig_ml

# ---------------------------------------------------------------- ML Service unavailable
fake.ml_down = True
n = len(fake.experiments)
r = c.post("/scenarios/train", json={"name": "base"})
assert r.status_code == 502 and "ml-service" in r.json()["detail"], r.text
assert fake.experiments[n]["status"] == "failed"
assert c.post("/scenarios/render", json={"name": "base", "frame_id": 1}).status_code == 502
assert c.post("/scenarios/ablation", json={}).status_code == 502
assert c.get("/models").status_code == 502
assert c.get(f"/scenarios/train/{tid}").status_code == 200                                      # finished runs need no ML Service
fake.ml_down = False

print("ALL OK")
