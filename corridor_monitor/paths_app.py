# -*- coding: utf-8 -*-
"""Resolve FY Project, model weights, the crowd_panic package and output dirs."""
from __future__ import annotations

import sys
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parent
FY_PROJECT = APP_ROOT.parent
CROWD_PANIC = FY_PROJECT / "crowd_panic"
FIRE_WEIGHTS = FY_PROJECT / "runs" / "detect" / "fire_smoke_corridor" / "weights" / "best.pt"
HALLWAY_VIDEOS = FY_PROJECT / "hallway-videos"
HALLWAY_PHOTOS = FY_PROJECT / "hallway-photos"
MATERIALS = FY_PROJECT / "materials"
OUTPUTS = APP_ROOT / "outputs"
SHOTS = APP_ROOT / "screenshots"
SAMPLES = APP_ROOT / "samples"
LOGS = APP_ROOT / "logs"


def ensure_dirs() -> None:
    for p in (OUTPUTS, SHOTS, SAMPLES, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def add_crowd_panic_to_path() -> Path:
    if not CROWD_PANIC.is_dir():
        raise FileNotFoundError(f"未找到逃窜检测目录: {CROWD_PANIC}")
    path = str(CROWD_PANIC)
    if path not in sys.path:
        sys.path.insert(0, path)
    return CROWD_PANIC


def venv_pythonw() -> Path:
    return CROWD_PANIC / ".venv" / "Scripts" / "pythonw.exe"


def venv_python() -> Path:
    return CROWD_PANIC / ".venv" / "Scripts" / "python.exe"


def ffmpeg_exe() -> Path:
    add_crowd_panic_to_path()
    from find_or_get_ffmpeg import get_ffmpeg
    return Path(get_ffmpeg())
