"""Тест файловых эндпоинтов Storage.
Запуск: cd services/storage && PYTHONPATH=. python tests/test_files.py
(нужны fastapi, httpx, sqlalchemy, pyyaml; Postgres не нужен — используется sqlite)."""
import hashlib
import os
import tempfile
from pathlib import Path

import yaml

tmp = Path(tempfile.mkdtemp())
files = tmp / "files"

yaml.safe_dump(
    {
        "service_name": "storage", "port": 8000, "log_file": str(tmp / "s.log"),
        "db": {"host": "x", "port": 1, "connect_retries": 1},
        "files_dir": str(files), "max_file_mb": 1,
    },
    open(tmp / "s.yaml", "w"),
)
os.environ["CONFIG_PATH"] = str(tmp / "s.yaml")
os.environ["DATABASE_URL"] = f"sqlite:///{tmp / 't.db'}"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def no_leftovers():
    return list((files / ".tmp").iterdir()) == []


with TestClient(app) as c:
    assert c.get("/health").status_code == 200

    # создание, чтение, перезапись
    d1 = os.urandom(5000)
    r = c.put("/files/frames/s000_f00.npz", content=d1)
    assert r.status_code == 201, r.text
    assert r.json() == {"path": "frames/s000_f00.npz", "size_bytes": 5000, "sha256": sha(d1)}
    assert c.get("/files/frames/s000_f00.npz").content == d1

    d2 = os.urandom(3000)
    r = c.put("/files/frames/s000_f00.npz", content=d2)
    assert r.status_code == 200 and r.json()["size_bytes"] == 3000
    assert c.get("/files/frames/s000_f00.npz").content == d2

    # проверка контрольной суммы
    r = c.put("/files/x/ok.bin", content=b"abc", headers={"X-Content-SHA256": sha(b"abc")})
    assert r.status_code == 201
    r = c.put("/files/x/bad.bin", content=b"abc", headers={"X-Content-SHA256": "0" * 64})
    assert r.status_code == 422
    assert c.get("/files/x/bad.bin").status_code == 404 and no_leftovers()

    # пустое тело и превышение лимита (по Content-Length и по потоку без него)
    assert c.put("/files/x/empty.bin", content=b"").status_code == 400
    assert c.put("/files/x/big.bin", content=os.urandom(1_100_000)).status_code == 413
    chunks = (os.urandom(100_000) for _ in range(11))
    assert c.put("/files/x/big2.bin", content=chunks).status_code == 413
    assert c.get("/files/x/big.bin").status_code == 404 and c.get("/files/x/big2.bin").status_code == 404
    assert no_leftovers()

    # недопустимые пути; ничего не должно появиться вне files_dir
    for bad in (".hidden", "a/.x", "a%20b", "a%5Cb", "..%2Fsecret", "%2e%2e%2fsecret", "a%2F%2Fb", "a%3Ab"):
        r = c.put(f"/files/{bad}", content=b"x")
        assert r.status_code in (400, 404), (bad, r.status_code)
        assert c.get(f"/files/{bad}").status_code in (400, 404), bad
    assert c.put("/files/" + "a" * 300, content=b"x").status_code == 400
    assert not (tmp / "secret").exists()

    # конфликты путей
    assert c.put("/files/frames/s000_f00.npz/inner", content=b"x").status_code == 409   # родитель — файл
    assert c.put("/files/frames", content=b"x").status_code == 409                        # путь — каталог

    # список: префикс, пагинация, служебный .tmp не виден
    for i in range(3):
        c.put(f"/files/frames/s001_f0{i}.npz", content=b"data%d" % i)
    lst = c.get("/files?prefix=frames/").json()
    assert lst["total"] == 4 and all(i["path"].startswith("frames/") for i in lst["items"])
    page = c.get("/files?prefix=frames/&limit=2&offset=1").json()
    assert page["total"] == 4 and len(page["items"]) == 2
    assert page["items"][0]["path"] == "frames/s001_f00.npz"
    assert all(not i["path"].startswith(".") for i in c.get("/files").json()["items"])
    assert c.get("/files?limit=0").status_code == 422

    # удаление и очистка пустых каталогов
    assert c.delete("/files/x/ok.bin").status_code == 204
    assert c.delete("/files/x/ok.bin").status_code == 404
    assert not (files / "x").exists()
    assert c.get("/files/nope.bin").status_code == 404

    # CRUD метаданных по-прежнему работает
    r = c.post("/frames", json={"scene": "s000", "gbuffer_path": "frames/s000_f00.npz",
                                "target_path": "frames/s000_f00.npz"})
    assert r.status_code == 201, r.text

print("ALL OK")
print(open(tmp / "s.log").read().splitlines()[-1])
