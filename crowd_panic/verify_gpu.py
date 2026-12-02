# -*- coding: utf-8 -*-
"""Verify ROCm PyTorch can run a real GPU tensor op on the RX 9070 XT."""
import os
import sys
import time
import json
from pathlib import Path

# Prefer the discrete GPU if both the 9070 XT and the iGPU are visible.
# Do not hide devices; pick the 9070 XT by name after enumeration.

import torch
from paths import LOGS, ensure_dirs


def pick_device():
    if not torch.cuda.is_available():
        return None, []
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    for i, name in enumerate(names):
        if "9070" in name:
            return i, names
    for i, name in enumerate(names):
        lowered = name.lower()
        if "radeon(tm) graphics" in lowered or lowered.endswith("graphics"):
            continue
        return i, names
    return 0, names


def main():
    ensure_dirs()
    info = {
        "python": sys.version,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda_is_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    idx, names = pick_device()
    info["device_names"] = names
    info["selected_index"] = idx
    if idx is None:
        info["ok"] = False
        info["error"] = "torch.cuda.is_available() is False"
        print(json.dumps(info, indent=2, ensure_ascii=False))
        (LOGS / "gpu_verify.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return 1

    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    info["selected_name"] = torch.cuda.get_device_name(idx)
    try:
        a = torch.randn(2048, 2048, device=device, dtype=torch.float32)
        b = torch.randn(2048, 2048, device=device, dtype=torch.float32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c = a @ b
        s = c.sum()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        info["matmul_sum"] = float(s.detach().cpu().item())
        info["matmul_seconds"] = elapsed
        info["result_device"] = str(c.device)
        info["ok"] = True
        info["note"] = "Real 2048x2048 matmul on selected GPU, not just a device listing."
    except Exception as exc:
        info["ok"] = False
        info["error"] = repr(exc)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        (LOGS / "gpu_verify.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return 2

    print(json.dumps(info, indent=2, ensure_ascii=False))
    (LOGS / "gpu_verify.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("GPU verification OK" if info["ok"] else "GPU verification FAILED")
    return 0 if info["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
