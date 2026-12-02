# -*- coding: utf-8 -*-
"""Build short evaluation clips from hallway footage + project fire/smoke materials."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from paths_app import FY_PROJECT, HALLWAY_VIDEOS, MATERIALS, SAMPLES, ensure_dirs, ffmpeg_exe


def _alpha_overlay(bg, fg, x, y):
    h, w = bg.shape[:2]
    fh, fw = fg.shape[:2]
    if fg.ndim == 2:
        fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
    if fg.shape[2] == 3:
        gray = cv2.cvtColor(fg, cv2.COLOR_BGR2GRAY)
        alpha = np.clip((gray.astype(np.float32) / 255.0 - 0.05) / 0.35, 0, 1)
        fg_bgr = fg
    else:
        alpha = fg[:, :, 3].astype(np.float32) / 255.0
        fg_bgr = fg[:, :, :3]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + fw), min(h, y + fh)
    if x2 <= x1 or y2 <= y1:
        return bg
    fx1, fy1 = x1 - x, y1 - y
    fx2, fy2 = fx1 + (x2 - x1), fy1 + (y2 - y1)
    roi = bg[y1:y2, x1:x2].astype(np.float32)
    piece = fg_bgr[fy1:fy2, fx1:fx2].astype(np.float32)
    a = alpha[fy1:fy2, fx1:fx2]
    if a.ndim == 2:
        a = a[:, :, None]
    out = a * piece + (1.0 - a) * roi
    bg[y1:y2, x1:x2] = np.clip(out, 0, 255).astype(np.uint8)
    return bg


def _load_sprite(path: Path, max_h: int):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    h, w = im.shape[:2]
    if h < 8 or w < 8:
        raise RuntimeError(f"sprite too small: {path}")
    scale = max_h / float(h)
    im = cv2.resize(im, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_LINEAR)
    return im


def _write_h264(frames, fps, size, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + "_raw.mp4")
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for fr in frames:
        wr.write(fr)
    wr.release()
    import subprocess
    ffmpeg = ffmpeg_exe()
    cmd = [
        str(ffmpeg), "-y", "-i", str(tmp),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(dest),
    ]
    subprocess.run(cmd, check=True)
    try:
        tmp.unlink()
    except OSError:
        pass


def _pick_flame_sprites():
    """Prefer larger, saturated orange/red fire cutouts with an alpha channel."""
    fire_dir = MATERIALS / "fire_png"
    scored = []
    for p in fire_dir.glob("fire_*.png"):
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim < 3:
            continue
        h, w = im.shape[:2]
        if h * w < 40 * 40:
            continue
        if im.shape[2] == 4:
            vis = im[:, :, 3] > 10
            bgr = im[:, :, :3]
        else:
            vis = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 12
            bgr = im[:, :, :3]
        if vis.mean() < 0.15:
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hue, s, v = hsv[:, :, 0][vis], hsv[:, :, 1][vis], hsv[:, :, 2][vis]
        flame = float((((hue <= 25) | (hue >= 160)) & (s >= 70) & (v >= 50) & (v <= 250)).mean())
        if flame < 0.5:
            continue
        scored.append((flame * np.sqrt(h * w), p))
    scored.sort(reverse=True)
    return [p for _, p in scored[:10]]


def _pick_smoke_sprites():
    """Mid-size gray smoke cutouts, not full-frame landscape photographs."""
    smoke_dir = MATERIALS / "smoke_png"
    scored = []
    for p in smoke_dir.glob("smoke_*.png"):
        sz = p.stat().st_size
        if sz < 2000 or sz > 80000:
            continue
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim < 3:
            continue
        h, w = im.shape[:2]
        if h < 40 or w < 40 or h > 800 or w > 800:
            continue
        if im.shape[2] == 4:
            vis = im[:, :, 3] > 10
            bgr = im[:, :, :3]
        else:
            vis = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 12
            bgr = im
        if vis.mean() < 0.15:
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1][vis], hsv[:, :, 2][vis]
        # smoke: low sat, mid value
        haze = float(((s < 90) & (v >= 30) & (v <= 200)).mean())
        if haze < 0.3:
            continue
        scored.append((haze * np.sqrt(h * w), p))
    scored.sort(reverse=True)
    return [p for _, p in scored[:10]]


def _load_hallway_frames(max_sec=8.0, long_edge=1280):
    src = HALLWAY_VIDEOS / "5203510-hd_1920_1080_30fps.mp4"
    if not src.exists():
        src = HALLWAY_VIDEOS / "20837-312432073_medium.mp4"
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        scale = long_edge / max(h, w)
        if scale < 1:
            fr = cv2.resize(fr, (int(w * scale), int(h * scale)))
        frames.append(fr)
    cap.release()
    if len(frames) < 10:
        raise RuntimeError("source clip too short")
    need = int(round(fps * max_sec))
    while len(frames) < need:
        frames = frames + [f.copy() for f in frames]
    return frames[:need], fps


def _make_synth_clip():
    """Hold synthesized hallway+fire stills (the project's own training composites)."""
    syn = FY_PROJECT / "synthesized_final" / "images"
    imgs = sorted(syn.glob("13008039*_final_*.jpg"))
    if len(imgs) < 4:
        imgs = sorted(syn.glob("*_final_*.jpg"))
    imgs = imgs[:8]
    if not imgs:
        return None
    frames = []
    fps = 25.0
    hold = 20
    size = None
    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        scale = 1280 / max(h, w)
        if scale != 1:
            im = cv2.resize(im, (int(w * scale), int(h * scale)))
        if size is None:
            size = (im.shape[1], im.shape[0])
        elif (im.shape[1], im.shape[0]) != size:
            im = cv2.resize(im, size)
        for _ in range(hold):
            frames.append(im)
    if not frames:
        return None
    dest = SAMPLES / "pos_synth_hallway_fire.mp4"
    _write_h264(frames, fps, size, dest)
    print("wrote", dest, "frames", len(frames), "from", len(imgs), "stills")
    return dest


def make_clips():
    ensure_dirs()
    frames, fps = _load_hallway_frames()
    h, w = frames[0].shape[:2]

    neg = SAMPLES / "neg_hallway_5203510.mp4"
    _write_h264([f.copy() for f in frames], fps, (w, h), neg)
    print("wrote", neg)

    fire_paths = _pick_flame_sprites()
    if not fire_paths:
        raise RuntimeError("no suitable flame sprites")
    print("flame sprites", [p.name for p in fire_paths[:5]])
    sprites = [_load_sprite(p, max_h=int(h * 0.38)) for p in fire_paths[:6]]
    fire_on = int(round(fps * 1.5))
    rng = random.Random(1)
    fire_frames = []
    cx, cy = int(w * 0.62), int(h * 0.58)
    for i, base in enumerate(frames):
        fr = base.copy()
        if i >= fire_on:
            sp = sprites[(i // 4) % len(sprites)]
            jitter = (rng.randint(-6, 6), rng.randint(-4, 4))
            gain = 0.92 + 0.16 * rng.random()
            sp2 = sp.astype(np.float32)
            sp2[:, :, :3] *= gain
            sp2 = np.clip(sp2, 0, 255).astype(np.uint8)
            fr = _alpha_overlay(
                fr, sp2,
                cx - sp2.shape[1] // 2 + jitter[0],
                cy - sp2.shape[0] // 2 + jitter[1],
            )
        fire_frames.append(fr)
    fire_out = SAMPLES / "pos_hallway_with_fire.mp4"
    _write_h264(fire_frames, fps, (w, h), fire_out)
    print("wrote", fire_out)

    smoke_paths = _pick_smoke_sprites()
    print("smoke sprites", [p.name for p in smoke_paths[:5]])
    if smoke_paths:
        sm_sprites = [_load_sprite(p, max_h=int(h * 0.55)) for p in smoke_paths[:6]]
        smoke_on = int(round(fps * 1.2))
        smoke_frames = []
        cx, cy = int(w * 0.48), int(h * 0.38)
        for i, base in enumerate(frames):
            fr = base.copy()
            if i >= smoke_on:
                sp = sm_sprites[(i // 5) % len(sm_sprites)]
                fr = _alpha_overlay(fr, sp, cx - sp.shape[1] // 2, cy - sp.shape[0] // 2)
            smoke_frames.append(fr)
        smoke_out = SAMPLES / "pos_hallway_with_smoke.mp4"
        _write_h264(smoke_frames, fps, (w, h), smoke_out)
        print("wrote", smoke_out)

    _make_synth_clip()
    return 0


if __name__ == "__main__":
    raise SystemExit(make_clips())
