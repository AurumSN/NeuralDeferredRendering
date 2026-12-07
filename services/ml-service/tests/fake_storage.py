"""In-memory Storage for tests: models, frames and files (same status codes and JSON shapes)."""
import hashlib
import json
import re
from pathlib import Path

import httpx


class FakeStorage:
    """Таблица models и файловое хранилище Storage (те же коды ответов и формы JSON)."""

    def __init__(self):
        self.models, self.files, self.frames = [], {}, []
        self.downloads = 0
        self.fail_put = False
        self.race_once = False

    def __call__(self, req):
        path, q, method = req.url.path, dict(req.url.params), req.method
        body = json.loads(req.content) if req.headers.get("content-type", "").startswith("application/json") else None

        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})

        if path.startswith("/frames"):
            return self.frames_api(path, q)

        if path.startswith("/files"):
            return self.files_api(req, method, path, q)

        if path == "/models" and method == "POST":
            if self.race_once:                                 # параллельный запрос успел занять ту же версию
                self.race_once = False
                self.add({"name": body["name"], "version": body["version"], "kind": "other", "metrics": {}})

            if any(m["name"] == body["name"] and m["version"] == body["version"] for m in self.models):
                return httpx.Response(409, json={"detail": "conflict"})

            return httpx.Response(201, json=self.add(body))

        if path == "/models/latest":
            same = [m for m in self.models if m["name"] == q["name"]]

            if not same:
                return httpx.Response(404, json={"detail": "no versions"})

            return httpx.Response(200, json=max(same, key=lambda m: m["version"]))

        if path == "/models" and method == "GET":
            rows = [m for m in self.models if all(m[k] == q[k] for k in ("name", "kind") if k in q)]
            off, lim = int(q.get("offset", 0)), int(q.get("limit", 50))

            return httpx.Response(200, json={"items": rows[off:off + lim], "total": len(rows)})

        m = re.fullmatch(r"/models/(\d+)", path)

        if m:
            row = next((x for x in self.models if x["id"] == int(m[1])), None)

            if row is None:
                return httpx.Response(404, json={"detail": "not found"})

            if method == "PATCH":
                row.update(body)
            elif method == "DELETE":
                self.models.remove(row)

                return httpx.Response(204)

            return httpx.Response(200, json=row)

        return httpx.Response(404, json={"detail": "no route"})

    def add(self, body):
        row = {"id": len(self.models) + 100, "created_at": "2026-12-07T12:00:00Z", "weights_path": None,
               "metrics": {}, **body}
        self.models.append(row)

        return row

    def files_api(self, req, method, path, q):
        if path == "/files" and method == "GET":
            rows = [{"path": p, "size_bytes": len(b)} for p, b in sorted(self.files.items())
                    if p.startswith(q.get("prefix", ""))]
            off, lim = int(q.get("offset", 0)), int(q.get("limit", 100))

            return httpx.Response(200, json={"items": rows[off:off + lim], "total": len(rows)})

        rel = path[len("/files/"):]

        if method == "PUT":
            if self.fail_put:
                return httpx.Response(500, json={"detail": "disk error"})

            if req.headers.get("x-content-sha256") != hashlib.sha256(req.content).hexdigest():
                return httpx.Response(422, json={"detail": "sha256 mismatch"})

            existed = rel in self.files
            self.files[rel] = req.content

            return httpx.Response(200 if existed else 201, json={})

        if method == "GET" and rel in self.files:
            self.downloads += 1

            return httpx.Response(200, content=self.files[rel])

        if method == "DELETE":
            return httpx.Response(204 if self.files.pop(rel, None) is not None else 404)

        return httpx.Response(404, json={"detail": "not found"})

    def frames_api(self, path, q):
        if path == "/frames":
            rows = [f for f in self.frames if q.get("split", f["split"]) == f["split"]]
            off, lim = int(q.get("offset", 0)), int(q.get("limit", 50))

            return httpx.Response(200, json={"items": rows[off:off + lim], "total": len(rows)})

        row = next((f for f in self.frames if path == f"/frames/{f['id']}"), None)

        return httpx.Response(200, json=row) if row else httpx.Response(404, json={"detail": "not found"})

    def load_dataset(self, data_dir, prefix="frames"):
        """Загружает .npz из каталога как кадры и файлы Storage (split берётся из самого файла)."""
        import numpy as np

        for i, f in enumerate(sorted(Path(data_dir).glob("*.npz"))):
            with np.load(f) as z:
                split, scene = str(z["split"]), f.stem

            rel = f"{prefix}/{f.name}"
            self.files[rel] = f.read_bytes()
            self.frames.append({"id": i + 1, "scene": scene, "split": split, "gbuffer_path": rel,
                                "target_path": rel})
