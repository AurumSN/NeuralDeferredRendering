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

    def _get(self, path, **params):
        try:
            r = self._c.get(path, params=params)
        except httpx.HTTPError as e:
            raise StorageError(f"storage unreachable: {type(e).__name__}") from e

        if r.status_code != 200:
            raise StorageError(f"storage: GET {path} -> {r.status_code}: {r.text[:200]}")

        return r

    def _paginate(self, path, **params):
        items, offset = [], 0

        while True:
            body = self._get(path, limit=self._page, offset=offset, **params).json()
            items += body["items"]
            offset += len(body["items"])

            if not body["items"] or offset >= body["total"]:
                return items

    def list_frames(self, split=None):
        return self._paginate("/frames", **({"split": split} if split else {}))

    def fetch_frames(self, split, cache_dir, max_frames=None):
        frames = self.list_frames(split)[:max_frames]
        sizes = {f["path"]: f["size_bytes"] for f in self._paginate("/files")}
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
