import hashlib
import logging
import os
import uuid
from pathlib import Path

import httpx

log = logging.getLogger("ml-service")


class StorageError(RuntimeError):
    pass


class StorageClient:
    def __init__(self, base_url, timeout=30.0, page_size=500, transport=None):
        self._c = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
        self._page = page_size

    def request(self, method, path, **kwargs):
        try:
            return self._c.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise StorageError(f"storage unreachable: {type(e).__name__}") from e

    def _get(self, path, **params):
        r = self.request("GET", path, params=params)

        if r.status_code != 200:
            raise StorageError(f"storage: GET {path} -> {r.status_code}: {r.text[:200]}")

        return r

    def paginate(self, path, **params):
        items, offset = [], 0

        while True:
            body = self._get(path, limit=self._page, offset=offset, **params).json()
            items += body["items"]
            offset += len(body["items"])

            if not body["items"] or offset >= body["total"]:
                return items

    def list_frames(self, split=None):
        return self.paginate("/frames", **({"split": split} if split else {}))

    def fetch_frames(self, split, cache_dir, max_frames=None):
        frames = self.list_frames(split)[:max_frames]
        sizes = {f["path"]: f["size_bytes"] for f in self.paginate("/files")}
        out, downloaded = [], 0

        for fr in frames:
            rel = fr["gbuffer_path"]

            if rel not in sizes:
                raise StorageError(f"frame {fr['id']} refers to a missing file: {rel}")

            local = Path(cache_dir) / rel

            if not (local.is_file() and local.stat().st_size == sizes[rel]):
                self._download(rel, local)
                downloaded += 1

            out.append((local, fr))

        log.info("split=%s: %d frames (%d downloaded, %d from cache)",
                 split, len(out), downloaded, len(out) - downloaded)

        return out

    def ensure_local(self, rel, cache_dir):
        size = next((f["size_bytes"] for f in self.paginate("/files", prefix=rel) if f["path"] == rel), None)

        if size is None:
            raise StorageError(f"file not found in storage: {rel}")

        local = Path(cache_dir) / rel

        if not (local.is_file() and local.stat().st_size == size):
            self._download(rel, local)

        return local

    def upload_file(self, rel, local_path):
        data = Path(local_path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        r = self.request("PUT", f"/files/{rel}", content=data, headers={"X-Content-SHA256": digest})

        if r.status_code not in (200, 201):
            raise StorageError(f"storage: PUT /files/{rel} -> {r.status_code}: {r.text[:200]}")

        return {"path": rel, "size_bytes": len(data), "sha256": digest}

    def delete_file(self, rel):
        r = self.request("DELETE", f"/files/{rel}")

        if r.status_code not in (204, 404):
            raise StorageError(f"storage: DELETE /files/{rel} -> {r.status_code}: {r.text[:200]}")

    def _download(self, rel, local):
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(f"{local.name}.{uuid.uuid4().hex}.part")

        try:
            with self._c.stream("GET", f"/files/{rel}") as r:
                if r.status_code != 200:
                    raise StorageError(f"storage: GET /files/{rel} -> {r.status_code}")

                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)

            os.replace(tmp, local)
        except httpx.HTTPError as e:
            raise StorageError(f"storage: download of {rel} failed: {type(e).__name__}") from e
        finally:
            tmp.unlink(missing_ok=True)
