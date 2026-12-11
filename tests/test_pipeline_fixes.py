import importlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CV_AUTO_TRAINER_DB_URL", f"sqlite:///{tempfile.mkdtemp()}/t.db")
os.environ.setdefault("CV_AUTO_TRAINER_SECRET_KEY", "test-secret-key-for-pytest-0123456789")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from pipeline.local_trainer import LocalTrainer  # noqa: E402
from services.dataset_packer import split_dataset_stratified  # noqa: E402


def test_local_trainer_build_command_handles_windows_paths():
    trainer = LocalTrainer()
    trainer._output_dir = Path(r"C:\Users\demo\tmp\local_training_output\exp")
    cmd = trainer._build_command(
        {"model": "yolov8n.pt", "epochs": 2, "imgsz": 320, "device": "cpu"},
        Path(r"C:\Users\demo\tmp\dataset\data.yaml"),
    )
    assert cmd[1] == "-c"
    payload = json.loads(cmd[3])
    assert payload["data"].endswith("data.yaml")
    assert payload["device"] == "cpu"
    assert payload["resume"] is None


def test_resolve_frontend_path_points_to_project_root():
    training = importlib.import_module("routers.training")
    resolved = training._resolve_frontend_path("../backend/uploads/t1/dataset")
    assert "backend\\backend" not in str(resolved) and "backend/backend" not in str(resolved)
    assert resolved.parts[-4:] == ("backend", "uploads", "t1", "dataset")


def test_split_dataset_groups_augmented_images_and_keeps_val_non_empty(tmp_path):
    imgs, lbls = tmp_path / "im", tmp_path / "lb"
    imgs.mkdir(); lbls.mkdir()
    for base in ("a", "b", "c"):
        for stem in (base, f"{base}_aug00001", f"{base}_aug00002"):
            Image.new("RGB", (32, 32)).save(imgs / f"{stem}.jpg")
            (lbls / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    out = tmp_path / "ds"
    stats = split_dataset_stratified(str(imgs), str(lbls), str(out), (0.8, 0.1, 0.1), seed=42)
    assert stats["train"] > 0 and stats["val"] > 0
    # 同一原图和它的增强图必须在同一个 split（无数据泄漏）
    split_of = {}
    for split in ("train", "val", "test"):
        for f in (out / "labels" / split).glob("*.txt"):
            base = f.stem.split("_aug")[0]
            if base in split_of:
                assert split_of[base] == split
            split_of[base] = split


def test_list_artifacts_skips_float_and_dict_metadata(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = importlib.import_module("routers.files")
    auth = importlib.import_module("routers.auth")
    best_pt = tmp_path / "best.pt"
    best_pt.write_bytes(b"weights")
    task = SimpleNamespace(
        artifact_paths={
            "best.pt": str(best_pt),
            "best_map": 0.6169,  # float 不能触发 Path(float) TypeError
            "__multi_model__": {"step_1": {}},  # dict 也必须跳过
        }
    )
    monkeypatch.setattr(files, "get_task_for_user", lambda db, tid, user: task)
    app = FastAPI()
    app.include_router(files.router)
    app.dependency_overrides[auth.require_auth] = lambda: {"user_id": 1, "username": "u"}
    app.dependency_overrides[files.get_db] = lambda: None
    c = TestClient(app)
    r = c.get("/api/files/t1/artifacts")
    assert r.status_code == 200, r.text
    assert [x["name"] for x in r.json()["data"]] == ["best.pt"]
