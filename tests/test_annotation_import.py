import importlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

os.environ.setdefault("CV_AUTO_TRAINER_DB_URL", f"sqlite:///{tempfile.mkdtemp()}/t.db")
os.environ.setdefault("CV_AUTO_TRAINER_SECRET_KEY", "test-secret-key-for-pytest-0123456789")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from services.annotation_import import SOURCE_DIR, import_annotations, read_class_names  # noqa: E402


def _img(d: Path, name: str, size=(100, 100)):
    Image.new("RGB", size).save(d / name)


def _coco(d: Path, name="ann.json"):
    (d / name).write_text(json.dumps({
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
                   {"id": 2, "file_name": "missing.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20]},
                        {"id": 2, "image_id": 2, "category_id": 1, "bbox": [0, 0, 5, 5]}],
    }), encoding="utf-8")


def test_import_coco_writes_labels_classes_and_archives_source(tmp_path):
    _img(tmp_path, "a.jpg")
    _coco(tmp_path)
    s = import_annotations(tmp_path)
    assert s["imported"] and s["labeled_images"] == 1 and s["boxes"] == 1
    assert s["class_names"] == ["person", "dog"]
    assert read_class_names(tmp_path) == ["person", "dog"]
    assert (tmp_path / "a.txt").read_text().startswith("1 ")  # dog
    assert not (tmp_path / "missing.txt").exists()  # 本地没有的图片不产生孤儿标注
    assert (tmp_path / SOURCE_DIR / "ann.json").exists() and not (tmp_path / "ann.json").exists()
    assert import_annotations(tmp_path)["imported"] is False  # 再次调用不重复导入


def test_import_does_not_overwrite_existing_txt(tmp_path):
    _img(tmp_path, "a.jpg")
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    _coco(tmp_path)
    s = import_annotations(tmp_path)
    assert (tmp_path / "a.txt").read_text() == "0 0.5 0.5 0.1 0.1\n"
    assert s["skipped_existing"] == 1 and s["imported"] is False


def test_import_voc_and_reuses_classes_txt(tmp_path):
    _img(tmp_path, "a.jpg")
    _img(tmp_path, "b.jpg")
    (tmp_path / "classes.txt").write_text("dog\ncat\n")
    for stem, name in (("a", "cat"), ("b", "bird")):
        (tmp_path / f"{stem}.xml").write_text(
            "<annotation><size><width>100</width><height>100</height></size>"
            f"<object><name>{name}</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>"
            "</object></annotation>", encoding="utf-8")
    s = import_annotations(tmp_path)
    assert s["class_names"] == ["dog", "cat", "bird"]
    assert (tmp_path / "a.txt").read_text().startswith("1 ")
    assert (tmp_path / "b.txt").read_text().startswith("2 ")


def test_import_ignores_unrelated_json_and_empty_dir(tmp_path):
    _img(tmp_path, "a.jpg")
    (tmp_path / "other.json").write_text('{"hello": 1}')
    assert import_annotations(tmp_path)["imported"] is False
    assert (tmp_path / "other.json").exists()


# ── 接口 ───────────────────────────────────────────────────────────────

@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # files.py 导入时会在 cwd 下创建 uploads/
    files = importlib.import_module("routers.files")
    auth = importlib.import_module("routers.auth")
    monkeypatch.setattr(files, "UPLOAD_DIR", tmp_path / "uploads")
    task = SimpleNamespace(image_dir=None)
    monkeypatch.setattr(files, "get_task_for_user", lambda db, tid, user: task)
    app = FastAPI()
    app.include_router(files.router)
    app.dependency_overrides[auth.require_auth] = lambda: {"user_id": 1, "username": "u"}
    app.dependency_overrides[files.get_db] = lambda: SimpleNamespace(commit=lambda: None)
    c = TestClient(app)
    c.task = task
    c.root = tmp_path / "uploads" / "t1"
    c.dir = tmp_path / "uploads" / "t1" / "images"
    c.dir.mkdir(parents=True)
    return c


def test_endpoint_imports_and_check_annotations_reports_class_names(client):
    _img(client.dir, "a.jpg")
    _coco(client.dir)
    r = client.post("/api/files/t1/import-annotations")
    assert r.status_code == 200 and r.json()["data"]["imported"] is True
    d = client.get("/api/files/t1/check-annotations").json()["data"]
    assert d["has_annotations"] and d["class_names"] == ["person", "dog"] and d["detected_classes"] == [1]


def test_endpoint_rejects_traversal_and_missing_dir(client):
    assert client.post("/api/files/t1/import-annotations?subdir=../x").status_code == 400
    assert client.post("/api/files/t1/import-annotations?subdir=nope").status_code == 404


# ── 已上传视频拆帧（分块上传后使用） ───────────────────────────────────────

@pytest.fixture()
def fake_video_processor(monkeypatch):
    calls = {}
    mod = types.ModuleType("services.video_processor")
    mod.get_video_info = lambda p: {"fps": 25, "total_frames": 50, "width": 10, "height": 10, "duration_seconds": 2}

    def extract_frames(video_path, output_dir, mode, interval_seconds, max_frames):
        calls["args"] = (Path(video_path).name, Path(output_dir).name, mode, max_frames)
        return {"frame_count": 7}

    mod.extract_frames = extract_frames
    mod.extract_frames_for_vlm = lambda p, max_frames: (["b64"], [{}])
    monkeypatch.setitem(sys.modules, "services.video_processor", mod)
    return calls


def test_process_video_already_on_disk(client, fake_video_processor):
    # 分块上传到 subdir=videos 后文件就落在这里；该接口只负责拆帧
    (client.root / "videos").mkdir(parents=True, exist_ok=True)
    (client.root / "videos" / "v.mp4").write_bytes(b"v" * 10)
    r = client.post("/api/files/process-video?task_id=t1&video_name=v.mp4")
    assert r.status_code == 200, r.text
    body = r.json()["data"]
    assert body["frame_count"] == 7 and body["video_info"]["fps"] == 25
    assert fake_video_processor["args"] == ("v.mp4", "video_frames", "interval", 200)
    assert client.task.image_dir.endswith("video_frames")


def test_process_video_missing_and_traversal(client, fake_video_processor):
    assert client.post("/api/files/process-video?task_id=t1&video_name=nope.mp4").status_code == 404
    # 路径穿越会被截断为纯文件名，不会读到 videos/ 之外的文件
    (client.root / "secret.mp4").parent.mkdir(parents=True, exist_ok=True)
    (client.root / "secret.mp4").write_bytes(b"x")
    assert client.post("/api/files/process-video?task_id=t1&video_name=../secret.mp4").status_code == 404
