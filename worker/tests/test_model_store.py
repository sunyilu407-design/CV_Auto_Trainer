from pathlib import Path

from utils import model_store


def test_resolve_ultralytics_prefers_models_dir(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    (models_dir / "ultralytics").mkdir(parents=True)
    w = models_dir / "ultralytics" / "yolov8s-world.pt"
    w.write_bytes(b"fake-weight")
    monkeypatch.setenv("CV_AUTO_TRAINER_MODELS_DIR", str(models_dir))

    assert Path(model_store.resolve_ultralytics_weight("yolov8s-world.pt")) == w.resolve()
    assert model_store.resolve_ultralytics_weight("nonexistent.pt") == "nonexistent.pt"


def test_check_hf_repo_cache_rejects_incomplete_or_empty_dir(tmp_path):
    repo = tmp_path / "models--nvidia--LocateAnything-3B"
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    # 空目录或缺少权重 → 未安装（修复原代码只看 .exists() 的假就绪 bug）
    assert model_store.check_hf_repo_cache(repo)["installed"] is False

    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"123")
    assert model_store.check_hf_repo_cache(repo)["installed"] is True

    # 存在 .incomplete 文件 → 判定不完整
    (repo / "blobs").mkdir()
    (repo / "blobs" / "x.incomplete").write_bytes(b"part")
    details = model_store.check_hf_repo_cache(repo)
    assert details["installed"] is False
    assert len(details["incomplete_files"]) == 1


def test_clip_sync_copies_from_store_to_user_cache(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    (models_dir / "clip").mkdir(parents=True)
    store_clip = models_dir / "clip" / "ViT-B-32.pt"
    store_clip.write_bytes(b"clip-bytes")

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("CV_AUTO_TRAINER_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))

    synced = model_store.ensure_clip_cache_synced("ViT-B-32.pt")
    assert synced == store_clip
    assert (fake_home / ".cache" / "clip" / "ViT-B-32.pt").read_bytes() == b"clip-bytes"
