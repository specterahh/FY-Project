# -*- coding: utf-8 -*-
"""Capture the interactive desktop of this Windows machine (not the box)."""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from paths import SHOTS, ensure_dirs

PS_TEMPLATE = """
param([string]$OutPath)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.X, $b.Y, 0, 0, (New-Object System.Drawing.Size $b.Width, $b.Height))
$g.Dispose()
$bmp.Save($OutPath, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Output $OutPath
"""


def capture(name: str, wait: float = 0.0) -> Path:
    ensure_dirs()
    if wait:
        time.sleep(wait)
    dest = SHOTS / (name + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    script = SHOTS / "_capture.ps1"
    script.write_text(PS_TEMPLATE, encoding="utf-8")
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-OutPath", str(dest)],
        check=True,
    )
    print("saved", dest, "size", dest.stat().st_size if dest.exists() else 0)
    return dest


def capture_text(name: str, title: str, text: str) -> Path:
    ensure_dirs()
    tmp = SHOTS / "_preview.txt"
    tmp.write_text(text, encoding="utf-8")
    proc = subprocess.Popen(["notepad.exe", str(tmp)])
    time.sleep(1.5)
    maximize = (
        "Add-Type -TypeDefinition @"
        "\nusing System; using System.Runtime.InteropServices;"
        "\npublic class WinShow { [DllImport(\"user32.dll\")] public static extern bool ShowWindow(IntPtr h, int n); }"
        "\n@;\nGet-Process notepad -ErrorAction SilentlyContinue | ForEach-Object { [WinShow]::ShowWindow($_.MainWindowHandle, 3) | Out-Null }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", maximize], check=False)
    time.sleep(0.8)
    path = capture(name, wait=0.3)
    try:
        proc.terminate()
    except Exception:
        pass
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--text-file", default="")
    args = parser.parse_args()
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8", errors="replace")
        capture_text(args.name, "capture", text)
    else:
        capture(args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
