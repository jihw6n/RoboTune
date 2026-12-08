"""Local settings (cache locations, work directory) and environment/hardware descriptors."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

ENV_FILE_VAR = "ROBOTUNE_ENV_FILE"


def load_env_file(path: str | os.PathLike | None = None) -> dict[str, str]:
    """Read KEY=VALUE lines from `.env` (current directory) into os.environ without overriding it.

    This is where machine-specific locations live (HF_HUB_CACHE, TORCHINDUCTOR_CACHE_DIR,
    ROBOTUNE_WORK_DIR), so model weights and compile caches never land in the repository.
    """
    p = Path(path or os.environ.get(ENV_FILE_VAR) or ".env")
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def work_dir() -> Path:
    """Scratch space for reference outputs, raw action dumps and logs (may be large; not versioned)."""
    d = Path(os.environ.get("ROBOTUNE_WORK_DIR", ".work")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def hardware_info() -> dict[str, Any]:
    """Descriptor of the device the measurements run on (the "target GPU")."""
    info: dict[str, Any] = {"machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            major, minor = torch.cuda.get_device_capability(0)
            info.update(
                gpu=props.name,
                gpu_mem_gb=round(props.total_memory / 1e9, 2),
                gpu_capability=f"{major}.{minor}",
                gpu_sm_count=props.multi_processor_count,
            )
    except Exception:  # noqa: BLE001 - descriptor only
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,power.limit", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        if out:
            driver, power = (x.strip() for x in out.splitlines()[0].split(","))
            info["gpu_driver"] = driver
            info["gpu_power_limit_w"] = float(power)
    except Exception:  # noqa: BLE001
        pass
    info["id"] = slug(str(info.get("gpu", info.get("cpu", "cpu"))))
    return info


def software_info() -> dict[str, str]:
    from importlib import metadata

    out = {"python": platform.python_version()}
    for pkg in ("torch", "lerobot", "transformers", "scikit-learn", "robotune"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch

        out["cuda_runtime"] = str(torch.version.cuda)
        out["cudnn"] = str(torch.backends.cudnn.version())
    except Exception:  # noqa: BLE001
        pass
    return out


def gpu_other_usage_mb() -> float | None:
    """GPU memory held by *other* processes -- a non-zero value flags a contaminated timing run."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        me = os.getpid()
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        return float(sum((p.usedGpuMemory or 0) for p in procs if p.pid != me)) / 1e6
    except Exception:  # noqa: BLE001
        return None


def gpu_process_mb() -> float | None:
    """GPU memory of this process as the driver sees it (weights + activations + CUDA context)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        me = os.getpid()
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if p.pid == me and p.usedGpuMemory:
                return float(p.usedGpuMemory) / 1e6
    except Exception:  # noqa: BLE001
        pass
    return None
