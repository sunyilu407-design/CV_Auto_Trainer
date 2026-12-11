import importlib
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

os.environ.setdefault("CV_AUTO_TRAINER_DB_URL", f"sqlite:///{tempfile.mkdtemp()}/t.db")
os.environ.setdefault("CV_AUTO_TRAINER_SECRET_KEY", "test-secret-key-for-pytest-0123456789")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from models.db import Base, NegotiationConversation, Task  # noqa: E402
from services.dataset_packer import generate_data_yaml  # noqa: E402
from services.path_utils import resolve_portable_upload_path, to_portable_upload_path  # noqa: E402
from services.task_bundle import export_task_bundle, import_task_bundle  # noqa: E402


# ── M1: 路径可移植性 & CUDA 保护 ──────────────────────────────────────

def test_portable_path_roundtrip_and_cross_os_fallback(tmp_path):
    root = tmp_path / "uploads"
    img_dir = root / "task-1" / "images"
    img_dir.mkdir(parents=True)

    rel = to_portable_upload_path(img_dir, root)
    assert rel == "task-1/images"
    assert resolve_portable_upload_path(rel, root) == img_dir.resolve()

    # 模拟旧机器（Windows 或另一路径的 Linux）绝对路径在当前机器自动重映射
    old_win = r"F:\old_pc\backend\uploads\task-1\images"
    assert resolve_portable_upload_path(old_win, root, task_id="task-1") == img_dir.resolve()
    old_linux = "/mnt/old/backend/uploads/task-1/images"
    assert resolve_portable_upload_path(old_linux, root, task_id="task-1") == img_dir.resolve()


def test_generate_data_yaml_uses_relative_dot_path(tmp_path):
    ds = tmp_path / "dataset"
    ds.mkdir()
    out = generate_data_yaml(str(ds), ["cat", "dog"], str(ds / "data.yaml"))
    cfg = yaml.safe_load(Path(out).read_text(encoding="utf-8"))
    assert cfg["path"] == "."
    assert cfg["train"] == "images/train"


def test_cli_filter_torch_requirements(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cli

    req = tmp_path / "req.txt"
    req.write_text("torch>=2.0.0\ntorchvision>=0.15\nultralytics>=8.3.0\nalbumentations>=1.4.0\n", encoding="utf-8")
    filtered = cli._filter_torch_requirements(req).read_text(encoding="utf-8")
    assert "torch>=" not in filtered and "torchvision" not in filtered
    assert "ultralytics>=8.3.0" in filtered and "albumentations>=1.4.0" in filtered


def test_hardware_report_detects_cuda_mismatch(monkeypatch):
    from pipeline import gpu_manager

    monkeypatch.setattr(gpu_manager, "get_device", lambda: "cpu")
    monkeypatch.setattr(gpu_manager, "detect_nvidia_smi_gpu", lambda: {"name": "RTX 4090", "totalMemoryGB": 24.0})
    rep = gpu_manager.get_hardware_report()
    assert rep["device"] == "cpu"
    assert rep["cudaMismatch"] is True
    assert "RTX 4090" in (rep["warning"] or "")


def test_worker_http_proxy_returns_502_when_worker_down():
    import importlib.util

    backend_main = Path(__file__).resolve().parents[1] / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location("backend_main_under_test", backend_main)
    main_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_mod)
    c = TestClient(main_mod.app)
    r = c.get("/worker-api/gpu-info")
    # Worker 未启动时应返回 502 JSON 而不是 404 或 HTML
    assert r.status_code in (200, 502)
    if r.status_code == 502:
        assert "Worker unavailable" in r.json().get("detail", "")


def test_headless_runner_aborts_on_cuda_mismatch(monkeypatch):
    from pipeline import gpu_manager, headless_runner

    monkeypatch.setattr(
        gpu_manager,
        "get_hardware_report",
        lambda: {"device": "cpu", "name": "CPU", "totalMemoryGB": 16, "torchVersion": "2.x+cpu",
                 "cudaMismatch": True, "warning": "CUDA 未启用"},
    )
    with pytest.raises(RuntimeError, match="CUDA 未启用"):
        headless_runner.run_task_headless("nonexistent")


# ── M2 & M3: 服务端 Checkpoint + 单任务打包导出/导入 ────────────────────

@pytest.fixture()
def tasks_env(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    tasks_mod = importlib.import_module("routers.tasks")
    auth_mod = importlib.import_module("routers.auth")
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    monkeypatch.setattr(tasks_mod, "get_upload_root", lambda: upload_root)

    def _get_db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    app.include_router(tasks_mod.router)
    app.dependency_overrides[auth_mod.require_auth] = lambda: {"user_id": 1, "username": "u", "role": "admin"}
    app.dependency_overrides[tasks_mod.get_db] = _get_db
    return TestClient(app), Session, upload_root


def test_checkpoint_save_sanitizes_secrets_and_cpu_device(tasks_env):
    client, _Session, upload_root = tasks_env
    created = client.post("/api/tasks", json={"name": "cpu-task", "created_on_device": "cpu"}).json()
    tid = created["id"]

    # 准备一张模拟图片
    img_dir = upload_root / tid / "images"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(img_dir / "a.jpg")

    r = client.patch(f"/api/tasks/{tid}/checkpoint", json={
        "current_stage": "train_config",
        "completed_stages": ["upload", "intent_confirm", "labeling"],
        "vlm_result": {"classes": [{"class_name": "helmet", "prompt": "helmet"}]},
        "workflow_state": {
            "userDescription": "检测安全帽",
            "vlm_api_key": "sk-MUST-BE-STRIPPED",
            "nested": {"secret_token": "should-not-save", "keep": 123},
        },
        "train_config": {"model": "yolov8n.pt", "epochs": 2, "device": "cpu", "autodl_token": "secret"},
    })
    assert r.status_code == 200, r.text

    cp = client.get(f"/api/tasks/{tid}/checkpoint").json()["data"]
    assert cp["current_stage"] == "train_config"
    assert "labeling" in cp["completed_stages"]
    assert cp["created_on_device"] == "cpu"
    # API Key / secret 与 device='cpu' 均被剥离
    assert "vlm_api_key" not in cp["workflow_state"]
    assert "secret_token" not in cp["workflow_state"]["nested"]
    assert cp["workflow_state"]["nested"]["keep"] == 123
    assert "device" not in cp["train_config"]
    assert "autodl_token" not in cp["train_config"]
    assert cp["disk_state"]["image_count"] == 1


def test_bundle_export_import_roundtrip_excludes_secrets_and_blocks_zipslip(tasks_env, tmp_path):
    client, Session, upload_root = tasks_env
    created = client.post("/api/tasks", json={"name": "helmet-demo", "created_on_device": "cpu"}).json()
    tid = created["id"]

    # 写入图片、带旧绝对路径的 data.yaml、权重、协商记录
    tdir = upload_root / tid
    (tdir / "images").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(tdir / "images" / "sample.jpg")
    (tdir / "dataset").mkdir(parents=True)
    (tdir / "dataset" / "data.yaml").write_text(
        "path: C:\\old_machine\\dataset\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: helmet\n",
        encoding="utf-8",
    )
    (tdir / "local_training_output" / "exp" / "weights").mkdir(parents=True)
    (tdir / "local_training_output" / "exp" / "weights" / "best.pt").write_bytes(b"BIGWEIGHT")

    client.patch(f"/api/tasks/{tid}/checkpoint", json={
        "current_stage": "train_config",
        "completed_stages": ["upload", "labeling", "train_config"],
        "workflow_state": {"labelingImageDir": f"../backend/uploads/{tid}/images", "vlm_api_key": "sk-leak"},
        "train_config": {"model": "yolo11s.pt", "epochs": 50, "device": "cpu"},
    })
    db = Session()
    db.add(NegotiationConversation(task_id=tid, messages=[{"role": "user", "content": "识别安全帽"}], confirmed=True))
    db.commit()
    db.close()

    # 导出（默认不含权重）
    exp = client.get(f"/api/tasks/{tid}/export-bundle")
    assert exp.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(exp.content))
    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert "sk-leak" not in json.dumps(manifest)
    assert "files/local_training_output/exp/weights/best.pt" not in zf.namelist()
    # 打包内 data.yaml 已被规范化为 path: .
    bundled_yaml = yaml.safe_load(zf.read("files/dataset/data.yaml").decode("utf-8"))
    assert bundled_yaml["path"] == "."

    # 导入到新任务
    imp = client.post(
        "/api/tasks/import-bundle",
        files={"file": ("helmet-demo.cvproj.zip", exp.content, "application/zip")},
    )
    assert imp.status_code == 200, imp.text
    new_tid = imp.json()["data"]["task"]["id"]
    assert new_tid != tid

    cp = client.get(f"/api/tasks/{new_tid}/checkpoint").json()["data"]
    assert cp["current_stage"] == "train_config"
    assert cp["workflow_state"]["labelingImageDir"] == f"../backend/uploads/{new_tid}/images"
    assert cp["negotiation"]["messages"][0]["content"] == "识别安全帽"
    assert cp["disk_state"]["image_count"] == 1 and cp["disk_state"]["has_dataset"] is True
    assert "device" not in cp["train_config"]

    # Zip-Slip 防护测试
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as bz:
        bz.writestr("manifest.json", json.dumps({"task": {"name": "evil"}}))
        bz.writestr("files/../../escape.txt", "pwn")
    bad_res = client.post(
        "/api/tasks/import-bundle",
        files={"file": ("evil.zip", bad_zip.getvalue(), "application/zip")},
    )
    assert bad_res.status_code == 400
