"""Тест Collector. Запуск: cd services/collector && PYTHONPATH=. python tests/test_collector.py
(нужны fastapi, httpx, numpy, pyyaml)."""
import io
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml

tmp = Path(tempfile.mkdtemp())
data = tmp / "data"
data.mkdir()

yaml.safe_dump(
    {
        "service_name": "collector", "port": 8000, "log_file": str(tmp / "c.log"),
        "dataset_dir": str(data), "file_pattern": "*.npz", "batch_size": 2, "max_batch_size": 4,
    },
    open(tmp / "c.yaml", "w"),
)
os.environ["CONFIG_PATH"] = str(tmp / "c.yaml")


def make_frame(name, scene, frame, split):
    np.savez_compressed(
        data / name,
        material=np.zeros((8, 8), np.uint8), target=np.zeros((8, 8, 3), np.float16),
        light_pos=np.array([1, 2, 3], np.float32), light_color=np.ones(3, np.float32),
        cam_pos=np.zeros(3, np.float32), cam_target=np.ones(3, np.float32), fov_deg=np.float32(50),
        scene_id=np.int32(scene), frame_id=np.int32(frame), split=np.array(split),
    )


for i in range(4):
    make_frame(f"s000_f{i:02d}.npz", 0, i, "train")
make_frame("s001_f00.npz", 1, 0, "test")
(data / ".gitkeep").write_text("")             # такие файлы не должны попадать в датасет
(data / "notes.txt").write_text("hello")
(data / "s999_f00.npz").write_bytes(b"not a zip")   # битый файл

from fastapi.testclient import TestClient  # noqa: E402

import app.main as m  # noqa: E402

c = TestClient(m.app)

assert c.get("/health").status_code == 200
info = c.get("/info").json()
assert info["total"] == 6 and info["cursor"] == 0, info          # 5 нормальных + 1 битый, без .gitkeep и txt

b = c.get("/batch").json()                                        # размер по умолчанию = 2
assert [i["name"] for i in b["items"]] == ["s000_f00.npz", "s000_f01.npz"]
assert (b["cursor"], b["next_cursor"], b["total"]) == (0, 2, 6)
meta = b["items"][0]["meta"]
assert meta["scene_id"] == 0 and meta["split"] == "train" and meta["light"]["pos"] == [1, 2, 3], meta
assert meta["camera"]["fov_deg"] == 50 and meta["resolution"] == 8

assert c.get("/batch?size=0").status_code == 400
assert c.get("/batch?size=-1").status_code == 400
assert c.get("/batch?size=5").status_code == 400                 # больше max_batch_size
assert c.get("/batch?size=abc").status_code == 422

b = c.get("/batch?size=4").json()                                 # осталось 4: f02, f03, s001, битый
names = [i["name"] for i in b["items"]]
assert names == ["s000_f02.npz", "s000_f03.npz", "s001_f00.npz", "s999_f00.npz"], names
assert b["items"][3]["meta"] is None                             # битый файл не ломает батч
assert c.get("/batch").status_code == 410                        # датасет исчерпан
assert c.get("/info").json()["remaining"] == 0

assert c.post("/reset").status_code == 200
assert c.get("/batch").json()["cursor"] == 0                     # курсор сброшен

r = c.get("/files/s001_f00.npz")
assert r.status_code == 200
with np.load(io.BytesIO(r.content)) as z:
    assert int(z["scene_id"]) == 1 and str(z["split"]) == "test"
assert r.content == (data / "s001_f00.npz").read_bytes()
for bad in ("nope.npz", ".gitkeep", "notes.txt", "..%2Fc.yaml", "%2e%2e%2fc.yaml"):
    assert c.get(f"/files/{bad}").status_code == 404, bad

m.DATASET_DIR = tmp / "missing"                                   # каталога датасета нет
c.post("/reset")
assert c.get("/batch").status_code == 503
assert c.get("/health").status_code == 503

print("ALL OK")
print(open(tmp / "c.log").read().splitlines()[-1])
