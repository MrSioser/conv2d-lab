"""Визначення характеристик обчислювальних пристроїв (для БД і розділу «вимоги до апаратного забезпечення»)."""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any, Dict


def _cpu_model() -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        elif system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown CPU"


def _memory_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    try:
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return round(pages * page_size / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def detect_environment() -> str:
    """Коротка назва середовища виконання: Colab, macOS або Linux."""
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "Google Colab"
    return {"Darwin": "macOS", "Linux": "Linux", "Windows": "Windows"}.get(platform.system(), platform.system())


def describe_cpu() -> Dict[str, Any]:
    return {
        "kind": "cpu",
        "model": _cpu_model(),
        "cores": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}",
        "environment": detect_environment(),
    }


def describe_gpu() -> Dict[str, Any] | None:
    """Опис першого GPU NVIDIA або None, якщо GPU немає."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "kind": "gpu",
                "model": props.name,
                "cores": props.multi_processor_count,  # кількість SM
                "memory_gb": round(props.total_memory / 2**30, 1),
                "platform": f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}",
                "environment": detect_environment(),
            }
    except ImportError:
        pass
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            name = props["name"]
            return {
                "kind": "gpu",
                "model": name.decode() if isinstance(name, bytes) else str(name),
                "cores": props.get("multiProcessorCount"),
                "memory_gb": round(props["totalGlobalMem"] / 2**30, 1),
                "platform": f"CUDA runtime {cp.cuda.runtime.runtimeGetVersion()}",
                "environment": detect_environment(),
            }
    except Exception:
        pass
    return None


def describe_device(kind: str) -> Dict[str, Any]:
    if kind == "cpu":
        return describe_cpu()
    gpu = describe_gpu()
    if gpu is None:
        raise RuntimeError("GPU не знайдено")
    return gpu


def library_versions() -> Dict[str, str]:
    """Версії сторонніх бібліотек (для звіту й відтворюваності)."""
    versions = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "numba", "torch", "cupy", "pandas", "streamlit"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return versions
