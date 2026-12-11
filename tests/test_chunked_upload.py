import os
import tempfile

import pytest

os.environ.setdefault("CV_AUTO_TRAINER_DB_URL", f"sqlite:///{tempfile.mkdtemp()}/t.db")
os.environ.setdefault("CV_AUTO_TRAINER_SECRET_KEY", "test-secret-key-for-pytest-0123456789")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from routers import chunked_upload as router_mod  # noqa: E402
from routers.auth import require_auth  # noqa: E402
from services import chunked_upload as cu  # noqa: E402


class _Task:
    image_dir = None
    incremental_image_dir = None


class _DB:
    def commit(self):
        pass


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(router_mod, "UPLOAD_DIR", tmp_path)
    task = _Task()
    monkeypatch.setattr(router_mod, "get_task_for_user", lambda db, tid, user: task)
    app = FastAPI()
    app.include_router(router_mod.router)
    app.dependency_overrides[require_auth] = lambda: {"user_id": 1, "username": "u"}
    app.dependency_overrides[router_mod.get_db] = lambda: _DB()
    c = TestClient(app)
    c.task = task
    c.root = tmp_path
    return c


def _init(client, data: bytes, chunk=4, subdir="images", name="a.bin"):
    r = client.post("/api/files/chunked/init", json={
        "task_id": "t1", "filename": name, "total_size": len(data), "chunk_size": chunk, "subdir": subdir})
    assert r.status_code == 200, r.text
    return r.json()["data"]


def test_full_upload_with_resume_and_idempotent_chunks(client):
    data = b"0123456789ABCDEF!!"  # 18 字节 → 5 块（最后一块 2 字节）
    info = _init(client, data)
    uid, n = info["upload_id"], info["total_chunks"]
    assert n == 5
    for i in (0, 2, 4):
        assert client.put(f"/api/files/chunked/{uid}/chunk/{i}", content=data[i * 4:(i + 1) * 4]).status_code == 200
    # 模拟断线后查询进度，只补传缺失块；重复上传块 0 应幂等
    assert client.get(f"/api/files/chunked/{uid}").json()["data"]["received"] == [0, 2, 4]
    assert client.post(f"/api/files/chunked/{uid}/complete").status_code == 400  # 缺块
    for i in (0, 1, 3):
        assert client.put(f"/api/files/chunked/{uid}/chunk/{i}", content=data[i * 4:(i + 1) * 4]).status_code == 200
    r = client.post(f"/api/files/chunked/{uid}/complete")
    assert r.status_code == 200, r.text
    assert (client.root / "t1" / "images" / "a.bin").read_bytes() == data
    assert client.task.image_dir.endswith("images")
    assert not (client.root / ".chunks" / uid).exists()


def test_rejects_bad_chunk_size_and_index(client):
    uid = _init(client, b"x" * 10)["upload_id"]
    assert client.put(f"/api/files/chunked/{uid}/chunk/0", content=b"ab").status_code == 400
    assert client.put(f"/api/files/chunked/{uid}/chunk/9", content=b"abcd").status_code == 400


def test_rejects_traversal(client):
    r = client.post("/api/files/chunked/init", json={
        "task_id": "t1", "filename": "a", "total_size": 1, "chunk_size": 1, "subdir": "../x"})
    assert r.status_code == 400
    assert client.get("/api/files/chunked/..%2f..%2fetc").status_code in (404, 400)
    assert client.get("/api/files/chunked/" + "0" * 32).status_code == 404


def test_filename_is_sanitized(client):
    data = b"abcd"
    uid = _init(client, data, name="../../evil.txt")["upload_id"]
    client.put(f"/api/files/chunked/{uid}/chunk/0", content=data)
    client.post(f"/api/files/chunked/{uid}/complete")
    assert (client.root / "t1" / "images" / "evil.txt").exists()


def test_other_user_cannot_access(client):
    uid = _init(client, b"abcd")["upload_id"]
    client.app.dependency_overrides[require_auth] = lambda: {"user_id": 2, "username": "other"}
    assert client.get(f"/api/files/chunked/{uid}").status_code == 404


def test_service_invalid_id():
    with pytest.raises(cu.UploadError):
        cu.get_meta(__import__("pathlib").Path("."), "../../x")
