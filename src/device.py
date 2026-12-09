"""Device selection, mixed-precision context, and reproducibility helpers."""
from __future__ import annotations

import argparse
import contextlib
import json
from typing import Dict, Iterator, Optional

import torch

def has_xpu() -> bool:
    return bool(hasattr(torch, "xpu") and torch.xpu.is_available())

def resolve_device(prefer: str = "auto", allow_cpu: bool = False) -> torch.device:
    req = (prefer or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if has_xpu():
            return torch.device("xpu")
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError(
            "No GPU backend available (neither CUDA nor Intel XPU). "
            "Verify that a GPU-enabled PyTorch build is installed, "
            "or pass --allow_cpu (allow_cpu=True) to run on CPU."
        )

    dev = torch.device(req)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{prefer}' but torch.cuda.is_available() is False "
            f"(current torch={torch.__version__})."
        )
    if dev.type == "xpu" and not has_xpu():
        raise RuntimeError(
            f"Requested device '{prefer}' but torch.xpu.is_available() is False "
            f"(current torch={torch.__version__})."
        )
    return dev

@contextlib.contextmanager
def autocast_context(
    device: torch.device,
    enabled: bool = True,
    dtype: Optional[torch.dtype] = None,
) -> Iterator[None]:
    if not enabled or device.type not in ("cuda", "xpu"):
        yield
        return
    amp_dtype = dtype if dtype is not None else torch.bfloat16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
        yield

def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and has_xpu():
        torch.xpu.synchronize(device)

def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "xpu" and has_xpu():
        torch.xpu.empty_cache()

def seed_device(seed: int, device: Optional[torch.device] = None) -> None:
    torch.manual_seed(seed)
    dev_type = device.type if device is not None else None
    if (dev_type in (None, "cuda")) and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if (dev_type in (None, "xpu")) and has_xpu():
        torch.xpu.manual_seed_all(seed)

def get_device_info(device: torch.device) -> Dict[str, object]:
    info: Dict[str, object] = {
        "device": str(device),
        "backend": device.type,
        "torch_version": torch.__version__,
        "device_name": "CPU",
        "total_memory_gb": None,
    }
    idx = device.index if device.index is not None else 0
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(idx)
        info["device_name"] = torch.cuda.get_device_name(idx)
        info["total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    elif device.type == "xpu" and has_xpu():
        props = torch.xpu.get_device_properties(idx)
        info["device_name"] = torch.xpu.get_device_name(idx)
        info["total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info

def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect resolved PyTorch compute device.")
    parser.add_argument("--prefer", default="auto", help="auto | cuda | xpu | cpu")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback when no GPU is found")
    args = parser.parse_args()
    dev = resolve_device(prefer=args.prefer, allow_cpu=args.allow_cpu)
    print(json.dumps(get_device_info(dev), ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
