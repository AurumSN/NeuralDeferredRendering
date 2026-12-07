"""Тест сценария load_data на заглушках Collector и Storage (httpx.MockTransport).
Запуск: cd services/web-master && PYTHONPATH=. python tests/test_scenarios.py
(нужны fastapi, httpx, pyyaml; запущенные сервисы не требуются)."""
import hashlib
import json
import os
import re
import tempfile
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
    },
    open(tmp / "w.yaml", "w"),
)
os.environ["CONFIG_PATH"] = str(tmp / "w.yaml")

from fastapi.testclient import TestClient  # noqa: E402

from app import clients  # noqa: E402
from app.main import app  # noqa: E402


class Fake:
    """Минимальные заглушки Collector и Storage, различаются по имени хоста."""

    def __init__(self):
        self.files = {f"s000_f0{i}.npz": bytes([i]) * 100 for i in range(5)}   # датасет Collector
        self.cursor = 0
        self.bad_size = set()          # у этих файлов size_bytes в /batch не совпадёт с содержимым
        self.stored, self.frames, self.experiments = {}, [], []
        self.storage_down = False

    def __call__(self, req):
        if req.url.host == "storage" and self.storage_down:
            raise httpx.ConnectError("down", request=req)
        handler = {"collector": self.collector, "storage": self.storage}[req.url.host]

        return handler(req, req.url.path, dict(req.url.params))

    def collector(self, req, path, q):
        names = sorted(self.files)

        if path == "/info":
            return httpx.Response(200, json={"total": len(names), "cursor": self.cursor})

        if path == "/reset":
            self.cursor = 0

            return httpx.Response(200, json={"status": "reset"})

        if path == "/batch":
            if self.cursor >= len(names):
                return httpx.Response(410, json={"detail": "dataset exhausted"})

            start = self.cursor
            chunk = names[start:start + int(q["size"])]
            self.cursor += len(chunk)
            items = [
                {
                    "name": n, "size_bytes": len(self.files[n]) + (1 if n in self.bad_size else 0),
                    "meta": {"scene_id": 0, "frame_id": int(n[6:8]), "split": "train",
                             "camera": {"pos": [0, 0, 0]}, "light": {"pos": [1, 1, 1]}},
                }
                for n in chunk
            ]

            return httpx.Response(200, json={"items": items, "cursor": start,
                                             "next_cursor": self.cursor, "total": len(names)})

        m = re.fullmatch(r"/files/(.+)", path)

        if m and m[1] in self.files:
            return httpx.Response(200, content=self.files[m[1]])

        return httpx.Response(404, json={"detail": "not found"})

    def storage(self, req, path, q):
        body = json.loads(req.content) if req.headers.get("content-type", "").startswith("application/json") else None

        if req.method == "PUT" and path.startswith("/files/"):
            if req.headers.get("x-content-sha256") != hashlib.sha256(req.content).hexdigest():
                return httpx.Response(422, json={"detail": "sha256 mismatch"})

            existed = path in self.stored
            self.stored[path] = req.content

            return httpx.Response(200 if existed else 201, json={})

        for name, table in (("experiments", self.experiments), ("frames", self.frames)):
            if path == f"/{name}" and req.method == "POST":
                row = {"id": len(table) + 1, **body}
                table.append(row)

                return httpx.Response(201, json=row)

            if path == f"/{name}" and req.method == "GET":
                rows = [r for r in table
                        if all(r.get(k) == q[k] for k in ("gbuffer_path", "split", "scenario") if k in q)]

                return httpx.Response(200, json={"items": rows[:int(q.get("limit", 50))], "total": len(rows)})

            m = re.fullmatch(rf"/{name}/(\d+)", path)

            if m and req.method in ("PATCH", "GET"):
                row = table[int(m[1]) - 1]

                if req.method == "PATCH":
                    row.update(body)

                return httpx.Response(200, json=row)

        return httpx.Response(404, json={"detail": "not found"})


fake = Fake()
clients._transport = httpx.MockTransport(fake)
clients._clients.clear()
c = TestClient(app)

assert c.get("/health").status_code == 200

# обычная загрузка
r = c.post("/scenarios/load_data?size=3")
assert r.status_code == 200, r.text
rep = r.json()
assert (rep["status"], rep["loaded"], rep["created"], rep["updated"], rep["failed"]) == ("done", 3, 3, 0, [])
assert rep["collector"] == {"cursor": 3, "total": 5}
assert len(fake.frames) == 3 and len(fake.stored) == 3
fr = fake.frames[0]
assert fr["scene"] == "s000" and fr["split"] == "train" and fr["gbuffer_path"] == "frames/s000_f00.npz"
assert fake.stored["/files/frames/s000_f00.npz"] == fake.files["s000_f00.npz"]
exp = fake.experiments[0]
assert exp["scenario"] == "load_data" and exp["status"] == "done" and exp["result"]["created"] == 3
assert exp["params"] == {"size": 3, "reset": False}

# повторная загрузка тех же кадров обновляет записи и не плодит дубликаты
rep = c.post("/scenarios/load_data?size=3&reset=true").json()
assert (rep["created"], rep["updated"]) == (0, 3) and len(fake.frames) == 3

# остаток датасета (cursor=3, осталось 2), затем исчерпание
rep = c.post("/scenarios/load_data?size=3").json()
assert rep["created"] == 2 and rep["requested"] == 3 and len(fake.frames) == 5
r = c.post("/scenarios/load_data?size=3")
assert r.status_code == 409 and "exhausted" in r.json()["detail"]
assert fake.experiments[-1]["status"] == "failed" and "exhausted" in fake.experiments[-1]["result"]["error"]

# частичная ошибка: размер скачанного файла не совпал с заявленным
fake.frames.clear()
fake.stored.clear()
fake.bad_size = {"s000_f01.npz"}
r = c.post("/scenarios/load_data?size=3&reset=true")
rep = r.json()
assert r.status_code == 207 and rep["status"] == "failed" and rep["loaded"] == 2, rep
assert [f["name"] for f in rep["failed"]] == ["s000_f01.npz"] and "size mismatch" in rep["failed"][0]["error"]
assert len(fake.frames) == 2 and "/files/frames/s000_f01.npz" not in fake.stored
assert fake.experiments[-1]["status"] == "failed" and len(fake.experiments[-1]["result"]["failed"]) == 1
fake.bad_size.clear()

# Storage недоступен
fake.storage_down = True
n_exp = len(fake.experiments)
r = c.post("/scenarios/load_data")
assert r.status_code == 502 and "storage" in r.json()["detail"], r.text
assert len(fake.experiments) == n_exp
fake.storage_down = False

# валидация параметров
assert c.post("/scenarios/load_data?size=0").status_code == 422
assert c.post("/scenarios/load_data?size=100").status_code == 422

# чтение: история, кадры, состояние датасета
hist = c.get("/experiments").json()
assert hist["total"] == len(fake.experiments) >= 5
assert c.get("/experiments?scenario=load_data&limit=2").status_code == 200
assert c.get("/experiments/1").json()["scenario"] == "load_data"
assert c.get("/frames?split=train").json()["total"] == 2
ds = c.get("/dataset").json()
assert ds["collector"]["total"] == 5 and ds["stored_frames"]["train"] == 2 and ds["stored_frames"]["total"] == 2

print("ALL OK")
print(open(tmp / "w.log").read().splitlines()[-1])
