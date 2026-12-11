import subprocess
import torch
import gc
import threading
from contextlib import contextmanager

_current_stage = {"name": None, "cancelled": False, "lock": threading.Lock()}


def detect_nvidia_smi_gpu() -> dict | None:
    """用 nvidia-smi 探测物理 NVIDIA 显卡（即使当前装的是 CPU 版 PyTorch 也能检测到）。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0].split(",")
        name = first[0].strip()
        mem_gb = round(float(first[1].strip()) / 1024.0, 1) if len(first) > 1 else 0.0
        return {"name": name, "totalMemoryGB": mem_gb}
    except Exception:
        return None


def get_hardware_report() -> dict:
    """返回本机实时算力画像，含 CUDA 错配告警与推荐训练参数。"""
    device = get_device()
    torch_ver = getattr(torch, "__version__", "unknown")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        total = round(props.total_memory / 1e9, 1)
        used = round(torch.cuda.memory_allocated(0) / 1e9, 1)
        is_rocm = bool(getattr(torch.version, "hip", None)) or "+rocm" in torch_ver.lower()
        backend_label = "ROCm" if is_rocm else "CUDA"
        batch = 32 if total >= 48 else (16 if total >= 12 else (8 if total >= 6 else 4))
        return {
            "type": "gpu_info",
            "available": True,
            "device": "cuda",
            "gpuBackend": backend_label,
            "name": torch.cuda.get_device_name(0),
            "totalMemoryGB": total,
            "usedMemoryGB": used,
            "freeMemoryGB": round(total - used, 1),
            "torchVersion": torch_ver,
            "cudaMismatch": False,
            "nvidiaGpuDetected": None,
            "warning": None,
            "recommendedTrainConfig": {
                "model": "yolo11s.pt" if total >= 8 else "yolo11n.pt",
                "imgsz": 640,
                "batch": batch,
                "epochs": 50,
                "previewMode": False,
            },
        }
    if device == "mps":
        free = round(get_free_memory_gb(), 1)
        return {
            "type": "gpu_info",
            "available": True,
            "device": "mps",
            "name": "Apple Silicon (MPS)",
            "totalMemoryGB": free,
            "usedMemoryGB": 0.0,
            "freeMemoryGB": free,
            "torchVersion": torch_ver,
            "cudaMismatch": False,
            "nvidiaGpuDetected": None,
            "warning": None,
            "recommendedTrainConfig": {
                "model": "yolo11s.pt",
                "imgsz": 640,
                "batch": 8,
                "epochs": 50,
                "previewMode": False,
            },
        }
    nvidia = detect_nvidia_smi_gpu()
    warning = None
    if nvidia:
        warning = (
            f"检测到本机装有 NVIDIA 显卡 {nvidia['name']} ({nvidia['totalMemoryGB']} GB)，"
            f"但当前 PyTorch ({torch_ver}) 未启用 CUDA！请切回系统自带的 CUDA Python "
            f"（使用 `python cli.py setup --worker --system-python --keep-torch`），避免在显卡机器上用 CPU 空跑。"
        )
    return {
        "type": "gpu_info",
        "available": False,
        "device": "cpu",
        "name": "CPU",
        "totalMemoryGB": round(get_free_memory_gb(), 1),
        "usedMemoryGB": 0.0,
        "freeMemoryGB": round(get_free_memory_gb(), 1),
        "torchVersion": torch_ver,
        "cudaMismatch": bool(nvidia),
        "nvidiaGpuDetected": nvidia,
        "warning": warning,
        "recommendedTrainConfig": {
            "model": "yolov8n.pt",
            "imgsz": 320,
            "batch": 4,
            "epochs": 2,
            "previewMode": True,
        },
    }


def get_device() -> str:
    """获取可用的计算设备，优先级：CUDA > MPS > CPU"""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_free_memory_gb() -> float:
    """获取当前设备的可用内存（GB）"""
    device = get_device()
    if device == "cuda":
        return (
            torch.cuda.get_device_properties(0).total_memory
            - torch.cuda.memory_allocated(0)
        ) / 1e9
    elif device == "mps":
        # MPS 不提供精确的内存查询，使用系统工具估算
        import psutil
        return psutil.virtual_memory().available / 1e9
    else:
        import psutil
        return psutil.virtual_memory().available / 1e9


def should_enforce_memory_guard(device: str = None) -> bool:
    current_device = device or get_device()
    return current_device == "cuda"


class CancelError(Exception):
    """推理循环中检测到取消标志时抛出"""
    pass


@contextmanager
def gpu_stage(stage_name: str, required_gb: float = 2.0):
    """
    显存安全上下文管理器。
    进入时检查显存是否充足，退出时强制释放。
    支持取消：外部设置 _current_stage['cancelled'] = True 时，
    推理循环检测到标志后主动跳出并释放资源。
    """
    device = get_device()

    if should_enforce_memory_guard(device):
        free_gb = get_free_memory_gb()
        if free_gb < required_gb:
            raise MemoryError(
                f"阶段 [{stage_name}] 需要 {required_gb:.1f}GB 显存，"
                f"当前仅剩 {free_gb:.1f}GB（设备: {device}）"
            )

    with _current_stage["lock"]:
        _current_stage["name"] = stage_name
        _current_stage["cancelled"] = False

    try:
        yield
    finally:
        with _current_stage["lock"]:
            _current_stage["name"] = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.empty_cache()


def is_cancelled() -> bool:
    with _current_stage["lock"]:
        return _current_stage["cancelled"]


def cancel_current_stage():
    """收到 cancel 命令时调用，设置取消标志"""
    with _current_stage["lock"]:
        _current_stage["cancelled"] = True


def check_cancel_and_yield():
    """推理循环中周期性调用：检测到取消标志则抛出 CancelError"""
    if is_cancelled():
        raise CancelError("Stage cancelled by user")
