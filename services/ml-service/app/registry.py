import logging
import re
import tempfile
from pathlib import Path

from .checkpoint import load_checkpoint, save_checkpoint
from .storage_client import StorageError

log = logging.getLogger("ml-service")

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_RESERVE_ATTEMPTS = 5


class RegistryError(Exception):
    pass


class ModelNotFound(RegistryError):
    pass


class ModelNotReady(RegistryError):
    pass


def weights_path(name, version):
    return f"models/{name}/v{version}/model.pt"


def summarize(record):
    metrics = dict(record.get("metrics") or {})
    spec = metrics.pop("spec", None)

    return {
        "id": record["id"],
        "name": record["name"],
        "version": record["version"],
        "kind": record["kind"],
        "ready": bool(record.get("weights_path")),
        "created_at": record["created_at"],
        "spec": spec,
        "metrics": metrics,
    }


class ModelRegistry:
    def __init__(self, storage, cache_dir):
        self.storage = storage
        self.cache_dir = Path(cache_dir)

    def _expect(self, r, ok, what):
        if r.status_code not in ok:
            raise StorageError(f"storage: {what} -> {r.status_code}: {r.text[:200]}")

        return r

    def latest(self, name):
        r = self.storage.request("GET", "/models/latest", params={"name": name})

        if r.status_code == 404:
            return None

        return self._expect(r, (200,), "GET /models/latest").json()

    def get(self, model_id):
        r = self.storage.request("GET", f"/models/{model_id}")

        if r.status_code == 404:
            raise ModelNotFound(f"model {model_id} not found")

        return self._expect(r, (200,), f"GET /models/{model_id}").json()

    def resolve(self, model_id=None, name=None):
        if (model_id is None) == (name is None):
            raise ValueError("give exactly one of model_id and name")

        if model_id is not None:
            return self.get(model_id)

        record = self.latest(name)

        if record is None:
            raise ModelNotFound(f"no versions of model {name!r}")

        return record

    def list(self, name=None, kind=None):
        params = {k: v for k, v in (("name", name), ("kind", kind)) if v is not None}

        return self.storage.paginate("/models", **params)

    def _reserve(self, name, kind, metrics):
        for _ in range(_RESERVE_ATTEMPTS):
            last = self.latest(name)
            version = (last["version"] if last else 0) + 1
            r = self.storage.request("POST", "/models", json={
                "name": name, "version": version, "kind": kind, "metrics": metrics,
            })

            if r.status_code == 201:
                return r.json()

            if r.status_code != 409:
                self._expect(r, (201,), "POST /models")

        raise RegistryError(f"could not reserve a version for model {name!r}")

    def _discard(self, record_id, rel):
        try:
            self.storage.delete_file(rel)
            self.storage.request("DELETE", f"/models/{record_id}")
        except Exception:
            log.exception("cannot discard model record %s", record_id)

    def register(self, name, model, spec, *, metrics=None, history=None, kind=None):
        if not _NAME.match(name):
            raise ValueError("model name must be 1-64 characters: letters, digits, '_' and '-'")

        metrics = metrics or {}
        record = self._reserve(name, kind or spec["arch"], {"spec": spec, **metrics})
        rel = weights_path(name, record["version"])

        try:
            with tempfile.TemporaryDirectory() as d:
                ckpt = Path(d) / "model.pt"
                save_checkpoint(ckpt, model, spec, {"metrics": metrics, "history": history or []})
                self.storage.upload_file(rel, ckpt)

            r = self.storage.request("PATCH", f"/models/{record['id']}", json={"weights_path": rel})
            record = self._expect(r, (200,), f"PATCH /models/{record['id']}").json()
        except Exception:
            self._discard(record["id"], rel)
            raise

        log.info("registered model %s v%d (id=%d)", name, record["version"], record["id"])

        return record

    def update_metrics(self, model_id, metrics):
        record = self.get(model_id)
        merged = {**(record.get("metrics") or {}), **metrics}
        r = self.storage.request("PATCH", f"/models/{model_id}", json={"metrics": merged})

        return self._expect(r, (200,), f"PATCH /models/{model_id}").json()

    def load(self, record, device="cpu"):
        rel = record.get("weights_path")

        if not rel:
            raise ModelNotReady(f"model {record['id']} ({record['name']} v{record['version']}) has no weights yet")

        return load_checkpoint(self.storage.ensure_local(rel, self.cache_dir), device)

    def delete(self, model_id):
        record = self.get(model_id)

        if record.get("weights_path"):
            self.storage.delete_file(record["weights_path"])

        self._expect(self.storage.request("DELETE", f"/models/{model_id}"), (204, 404), f"DELETE /models/{model_id}")
