# -*- coding: utf-8 -*-
"""Locate ffmpeg, or download a portable gpl build into tools/ffmpeg (user-level)."""
from __future__ import annotations
import os, shutil, zipfile, urllib.request
from pathlib import Path

from paths import ROOT

CANDIDATES = [
    ROOT / "tools" / "ffmpeg" / "ffmpeg.exe",
    Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
]


def find_ffmpeg() -> Path | None:
    w = shutil.which("ffmpeg")
    if w:
        return Path(w)
    for p in CANDIDATES:
        if p.exists():
            return p
    return None


def get_ffmpeg() -> Path:
    found = find_ffmpeg()
    if found:
        return found
    dest_dir = ROOT / "tools" / "ffmpeg"
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
    zpath = dest_dir / "ffmpeg-release-essentials.zip"
    print("Downloading", url)
    urllib.request.urlretrieve(url, zpath)
    print("Unzipping", zpath, "size", zpath.stat().st_size)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest_dir)
    # find ffmpeg.exe inside
    hits = list(dest_dir.rglob("ffmpeg.exe"))
    if not hits:
        raise RuntimeError("ffmpeg.exe not found after unzip")
    # copy/link to tools/ffmpeg/ffmpeg.exe
    target = dest_dir / "ffmpeg.exe"
    if hits[0].resolve() != target.resolve():
        shutil.copy2(hits[0], target)
        ffprobe = hits[0].with_name("ffprobe.exe")
        if ffprobe.exists():
            shutil.copy2(ffprobe, dest_dir / "ffprobe.exe")
    print("ffmpeg at", target)
    return target


if __name__ == "__main__":
    p = get_ffmpeg()
    print("USING", p)
