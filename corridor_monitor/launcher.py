# -*- coding: utf-8 -*-
"""
Tiny no-console launcher compiled into CorridorMonitor.exe.

It does not bundle PyTorch / ROCm / YOLO. It only locates the existing
crowd_panic virtualenv and starts pythonw app.py in the application folder.
"""
from __future__ import annotations

import os
import sys
import ctypes
from pathlib import Path


def _msg(title: str, text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
    except Exception:
        sys.stderr.write(title + "\n" + text + "\n")


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).resolve().parent
    else:
        here = Path(__file__).resolve().parent
    if (here / "app.py").exists():
        return here
    if (here.parent / "app.py").exists():
        return here.parent
    return here


def main() -> int:
    app_dir = _app_dir()
    app_py = app_dir / "app.py"
    if not app_py.exists():
        _msg("走廊综合监测", f"未找到 app.py。\n请把启动器放在应用目录里。\n当前目录: {app_dir}")
        return 1
    fy = app_dir.parent
    pythonw = fy / "crowd_panic" / ".venv" / "Scripts" / "pythonw.exe"
    python = fy / "crowd_panic" / ".venv" / "Scripts" / "python.exe"
    exe = pythonw if pythonw.exists() else python
    if not exe.exists():
        _msg(
            "走廊综合监测",
            "未找到 crowd_panic 虚拟环境中的 Python。\n"
            f"期望路径:\n{pythonw}\n\n请先保证逃窜检测环境仍在原位置。",
        )
        return 2
    os.chdir(str(app_dir))
    # Hide console even if python.exe is used.
    creation = 0
    if os.name == "nt":
        creation = 0x08000000  # CREATE_NO_WINDOW
    import subprocess
    try:
        subprocess.Popen(
            [str(exe), str(app_py)],
            cwd=str(app_dir),
            close_fds=True,
            creationflags=creation,
        )
    except Exception as exc:
        _msg("走廊综合监测", f"启动失败:\n{exc}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
