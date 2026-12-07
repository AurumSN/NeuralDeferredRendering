"""Visualization test: static page, health, proxy to Web Master (httpx.MockTransport).
Run: cd services/visualization && PYTHONPATH=. python tests/test_visualization.py
(needs fastapi, httpx, pyyaml; running services are not required)."""
import json
import os
import tempfile
from pathlib import Path

import httpx
import yaml

tmp = Path(tempfile.mkdtemp())
yaml.safe_dump({"service_name": "visualization", "port": 8050, "log_file": str(tmp / "v.log"),
                "web_master_url": "http://web-master:8000", "http": {"connect_timeout_sec": 1, "read_timeout_sec": 5}},
               open(tmp / "v.yaml", "w"))
os.environ["CONFIG_PATH"] = str(tmp / "v.yaml")

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402

seen = []
state = {"down": False, "slow": False}


def upstream(req):
    if state["down"]:
        raise httpx.ConnectError("down", request=req)

    if state["slow"]:
        raise httpx.ReadTimeout("slow", request=req)

    seen.append((req.method, req.url.path, dict(req.url.params), req.content))

    if req.url.path == "/models/99":
        return httpx.Response(404, json={"detail": "model 99 not found"})

    if req.url.path == "/scenarios/report/1":
        return httpx.Response(200, content=b"<html>report</html>", headers={"content-type": "text/html; charset=utf-8"})

    return httpx.Response(200, json={"ok": True, "path": req.url.path})


main._transport = httpx.MockTransport(upstream)
c = TestClient(main.app)

assert c.get("/health").json() == {"service": "visualization", "status": "ok"}

page = c.get("/")
assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")

for marker in ("cv-ref", "cv-pred", "cv-err", "scenarios/render", "scenarios/train", "scenarios/ablation", "load_data", "id=\"tab-data\"", "tab-multi", "m-grid", "m-abl"):
    assert marker in page.text, marker

# GET: path and query (including repeated parameters) are forwarded
r = c.get("/api/frames?split=test&limit=5")
assert r.status_code == 200 and r.json()["path"] == "/frames"
assert seen[-1][:3] == ("GET", "/frames", {"split": "test", "limit": "5"})

# POST: JSON body and content type are forwarded
body = {"model_id": 3, "frame_id": 7, "include_images": True}
r = c.post("/api/scenarios/render", json=body)
assert r.status_code == 200 and seen[-1][0] == "POST" and json.loads(seen[-1][3]) == body

# errors and content types pass through unchanged
r = c.get("/api/models/99")
assert r.status_code == 404 and r.json()["detail"] == "model 99 not found"
r = c.get("/api/scenarios/report/1")
assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and r.text == "<html>report</html>"

# Web Master unavailable
state["down"] = True
r = c.get("/api/status")
assert r.status_code == 502 and "web-master" in r.json()["detail"]
state["down"], state["slow"] = False, True
assert c.get("/api/status").status_code == 504
state["slow"] = False

assert c.put("/api/status").status_code == 405                      # only GET and POST are proxied
assert c.get("/health").status_code == 200

print("ALL OK")
