import json
import os
import sys
import time
import signal
import subprocess
import threading
from pathlib import Path
from typing import Optional, Callable

# 训练子进程脚本：参数通过 argv[1] 的 JSON 传入，避免把 Windows 路径（含 \U、\t 等）拼进代码字符串导致 SyntaxError。
_TRAIN_SCRIPT = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "from ultralytics import YOLO\n"
    "p = json.loads(sys.argv[1])\n"
    "if p.get('resume'):\n"
    "    YOLO(p['resume']).train(resume=True)\n"
    "else:\n"
    "    kw = dict(data=p['data'], epochs=p['epochs'], imgsz=p['imgsz'], lr0=p['lr0'],\n"
    "              patience=p['patience'], project=p['project'], name='exp', exist_ok=True, device=p['device'])\n"
    "    if p.get('batch') is not None:\n"
    "        kw['batch'] = p['batch']\n"
    "    YOLO(p['model']).train(**kw)\n"
    "best_pt = Path(p['project']) / 'exp' / 'weights' / 'best.pt'\n"
    "if best_pt.is_file() and p.get('export_formats'):\n"
    "    m = YOLO(str(best_pt))\n"
    "    for fmt in p['export_formats']:\n"
    "        try:\n"
    "            m.export(format=fmt, imgsz=p['imgsz'])\n"
    "        except Exception as exc:\n"
    "            print(f'[export warning] {fmt} failed: {exc}', file=sys.stderr)\n"
)


def resolve_train_device(cfg: dict):
    """训练设备：显式 cfg['device'] 优先；否则用前端传来的 local_device（GPU 可用时）；无 CUDA 时回退 mps/cpu。"""
    explicit = cfg.get("device")
    if explicit not in (None, ""):
        return explicit
    try:
        import torch

        if torch.cuda.is_available():
            return int(cfg.get("local_device", 0) or 0)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class LocalTrainer:
    """
    本地 GPU 训练器。
    通过子进程运行 Ultralytics 训练，显存与 Worker 主进程完全隔离。
    """

    def __init__(self):
        self._process: Optional[subprocess.Popen] = None
        self._stop_flag = False
        self._finished = threading.Event()
        self._output_dir = None
        self._log_path: Optional[Path] = None

    def train(
        self,
        dataset_dir: str,
        train_config: dict,
        progress_callback: Optional[Callable] = None,
        data_yaml: str | None = None,
    ) -> dict:
        self._output_dir = (
            Path(dataset_dir).parent / "local_training_output" / "exp"
        )
        os.makedirs(self._output_dir, exist_ok=True)

        # 增量模式：使用合并后的 data.yaml；首次训练：自动生成
        yaml_path = Path(data_yaml) if data_yaml else (Path(dataset_dir) / "data.yaml")
        cmd = self._build_command(train_config, yaml_path)

        # stdout/stderr 写入日志文件：不能用 PIPE 且不读取，Ultralytics 输出量大，管道写满会把训练卡死。
        self._log_path = self._output_dir.parent / "train.log"
        self._finished.clear()
        with open(self._log_path, "wb") as log:
            self._process = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                shell=False,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            )

        poller = threading.Thread(
            target=self._poll_progress,
            args=(progress_callback, train_config),
            daemon=True,
        )
        poller.start()

        try:
            returncode = self._process.wait()
        finally:
            self._finished.set()
            poller.join(timeout=15)

        artifacts = self._collect_artifacts()

        # 从 results.csv 读取最终 best mAP，写入 artifacts
        best_map = self._read_final_map()
        if best_map is not None:
            artifacts["best_map"] = best_map

        if returncode != 0 and not self._stop_flag:
            raise RuntimeError(
                f"本地训练子进程异常退出（code {returncode}），日志 {self._log_path}：\n{self._log_tail()}"
            )

        return artifacts

    def _log_tail(self, max_chars: int = 3000) -> str:
        try:
            return self._log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
        except (OSError, AttributeError):
            return ""

    def _build_command(self, cfg: dict, data_yaml: Path) -> list[str]:
        from utils.model_store import resolve_ultralytics_weight

        export_formats = cfg.get("export_formats") or cfg.get("exportFormats") or []
        raw_batch = cfg.get("batch")
        batch = int(raw_batch) if raw_batch not in (None, "") else None
        params = {
            "model": resolve_ultralytics_weight(cfg.get("model", "yolov8s.pt")),
            "data": str(data_yaml),
            "epochs": int(cfg.get("epochs", 100)),
            "imgsz": int(cfg.get("imgsz", 640)),
            "lr0": float(cfg.get("lr0", 0.01)),
            "patience": int(cfg.get("patience", 20)),
            "batch": batch,
            "project": str(Path(self._output_dir).parent),
            "device": resolve_train_device(cfg),
            "export_formats": list(export_formats),
            "resume": (
                str(Path(self._output_dir) / "weights" / "last.pt") if cfg.get("resume_last", False) else None
            ),
        }
        return [sys.executable, "-c", _TRAIN_SCRIPT, json.dumps(params)]

    def _poll_progress(
        self,
        progress_callback: Optional[Callable],
        cfg: dict,
    ):
        results_csv = self._output_dir / "results.csv"
        while not self._finished.wait(10):
            if self._stop_flag:
                break
            if not results_csv.exists():
                continue
            try:
                with open(results_csv, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                if len(lines) < 2:
                    continue
                header = [h.strip() for h in lines[0].split(",")]
                map_col = header.index("metrics/mAP50(B)") if "metrics/mAP50(B)" in header else 6
                last_line = lines[-1].strip()
                if not last_line:
                    continue
                parts = last_line.split(",")
                if len(parts) > map_col:
                    current_epoch = int(float(parts[0].strip()))
                    current_map = float(parts[map_col].strip())
                    if progress_callback:
                        progress_callback({
                            "current_epoch": current_epoch,
                            "total_epochs": cfg.get("epochs", 100),
                            "current_map": current_map,
                            "done": current_epoch >= cfg.get("epochs", 100),
                        })
            except (ValueError, IndexError, OSError):
                continue

    def _collect_artifacts(self) -> dict:
        weights_dir = self._output_dir / "weights"
        artifacts = {}
        for fname in ["best.pt", "last.pt", "best.onnx", "best.engine", "best.mlpackage", "best.tflite"]:
            fpath = weights_dir / fname
            if fpath.exists():
                artifacts[fname] = str(fpath)
        for fname in [
            "results.csv",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "F1_curve.png",
            "P_curve.png",
            "R_curve.png",
            "PR_curve.png",
        ]:
            fpath = self._output_dir / fname
            if fpath.exists():
                artifacts[fname] = str(fpath)
        return artifacts

    def _read_final_map(self) -> float | None:
        """
        从 results.csv 最后一行读取 best mAP50 值。
        Ultralytics results.csv 列（YOLO11, approximate order）：
          0=epoch, 1=train/box_loss, 2=train/cls_loss, 3=train/dfl_loss,
          4=metrics/precision(B), 5=metrics/recall(B), 6=metrics/mAP50(B),
          7=metrics/mAP50-95(B)
        改用 header 查找而非固定 index，避免版本间列顺序差异导致读错。
        """
        results_csv = self._output_dir / "results.csv"
        if not results_csv.exists():
            return None
        try:
            with open(results_csv, encoding="utf-8") as f:
                lines = f.readlines()
            if not lines:
                return None
            header = [h.strip() for h in lines[0].strip().split(",")]
            try:
                map50_col = header.index("metrics/mAP50(B)")
            except ValueError:
                return None
            for line in reversed(lines[1:]):
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split(",")
                if len(parts) > map50_col:
                    try:
                        return float(parts[map50_col].strip())
                    except ValueError:
                        continue
        except OSError:
            pass
        return None

    def cancel(self):
        self._stop_flag = True
        if self._process is None:
            return
        try:
            if os.name == "nt":
                self._process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self._process.send_signal(signal.SIGTERM)
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
