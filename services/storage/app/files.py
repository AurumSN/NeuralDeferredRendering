import hashlib
import os
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

_SEGMENT = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")
_MAX_PATH_LEN = 255


def make_router(cfg, log):
    root = Path(cfg["files_dir"]).resolve()
    max_bytes = int(cfg.get("max_file_mb", 200)) * 1024 * 1024
    tmp_dir = root / ".tmp"

    root.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(exist_ok=True)

    for leftover in tmp_dir.iterdir():
        leftover.unlink()

    router = APIRouter(tags=["files"])

    def resolve(rel):
        parts = rel.split("/")

        if len(rel) > _MAX_PATH_LEN or not all(_SEGMENT.match(p) for p in parts):
            raise HTTPException(
                400,
                "invalid path: segments of letters, digits, '.', '_', '-' separated by '/', "
                "not starting with '.'",
            )

        full = (root / rel).resolve()

        if root not in full.parents:
            raise HTTPException(400, "invalid path")

        return full

    @router.put("/files/{path:path}", summary="Upload (create or overwrite) a file; body = raw bytes")
    async def put_file(path: str, request: Request):
        full = resolve(path)
        expected = request.headers.get("x-content-sha256")

        try:
            declared = int(request.headers.get("content-length", 0))
        except ValueError:
            raise HTTPException(400, "bad content-length")

        if declared > max_bytes:
            raise HTTPException(413, f"file too large (max {max_bytes} bytes)")

        if full.is_dir():
            raise HTTPException(409, "path is a directory")

        tmp = tmp_dir / uuid.uuid4().hex
        sha = hashlib.sha256()
        size = 0

        try:
            with open(tmp, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)

                    if size > max_bytes:
                        raise HTTPException(413, f"file too large (max {max_bytes} bytes)")

                    sha.update(chunk)
                    f.write(chunk)

            if size == 0:
                raise HTTPException(400, "empty body")

            digest = sha.hexdigest()

            if expected and expected.lower() != digest:
                raise HTTPException(422, f"sha256 mismatch: got {digest}")

            try:
                full.parent.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, NotADirectoryError):
                raise HTTPException(409, "a parent of this path is an existing file")

            existed = full.exists()
            os.replace(tmp, full)
        finally:
            tmp.unlink(missing_ok=True)

        log.info("file stored: %s (%d bytes, %s)", path, size, "overwritten" if existed else "new")

        return JSONResponse(
            {"path": path, "size_bytes": size, "sha256": digest},
            status_code=200 if existed else 201,
        )

    @router.get("/files", summary="List files with pagination and prefix filter")
    def list_files(
        prefix: str = "",
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ):
        rels = sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
        )
        rels = [r for r in rels if r.startswith(prefix)]
        page = rels[offset:offset + limit]

        return {
            "items": [{"path": r, "size_bytes": (root / r).stat().st_size} for r in page],
            "total": len(rels),
            "limit": limit,
            "offset": offset,
        }

    @router.get("/files/{path:path}", summary="Download a file")
    def get_file(path: str):
        full = resolve(path)

        if not full.is_file():
            raise HTTPException(404, f"file not found: {path}")

        return FileResponse(full, media_type="application/octet-stream", filename=full.name)

    @router.delete("/files/{path:path}", status_code=204, summary="Delete a file")
    def delete_file(path: str):
        full = resolve(path)

        if not full.is_file():
            raise HTTPException(404, f"file not found: {path}")

        full.unlink()
        parent = full.parent

        while parent != root and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent

        log.info("file deleted: %s", path)

    return router
