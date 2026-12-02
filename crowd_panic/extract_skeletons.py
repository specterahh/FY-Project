# -*- coding: utf-8 -*-
"""Run RTMO on every clip, track people, write skeleton sequences and overlay samples."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from paths import SPLITS, SKELETONS, SAMPLES, MODELS, RTMO_DIR, LOGS, ensure_dirs

COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
T_LEN = 32
STRIDE = 8


def pick_onnx_device():
    """Prefer DirectML on Windows AMD GPUs; fall back to CPU."""
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except Exception:
        providers = []
    if "DmlExecutionProvider" in providers:
        return "onnxruntime", "dml", providers
    if "CUDAExecutionProvider" in providers:
        return "onnxruntime", "cuda", providers
    return "onnxruntime", "cpu", providers


def load_rtmo():
    from rtmlib import Body
    from rtmlib.tools import base as rtmbase
    backend, device, providers = pick_onnx_device()
    # rtmlib does not list DirectML; register it and prefer the 9070 XT (often adapter 1).
    if "DmlExecutionProvider" in providers:
        dml_id = 1 if len([p for p in providers]) >= 0 else 0
        try:
            import torch
            if torch.cuda.is_available():
                names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                for i, n in enumerate(names):
                    if "9070" in n:
                        dml_id = i
                        break
        except Exception:
            pass
        rtmbase.RTMLIB_SETTINGS.setdefault("onnxruntime", {})
        rtmbase.RTMLIB_SETTINGS["onnxruntime"]["dml"] = ("DmlExecutionProvider", {"device_id": int(dml_id)})
        device = "dml"
    print("RTMO backend", backend, "device", device, "providers", providers)
    body = Body(pose="rtmo", mode="balanced", backend=backend, device=device)
    if hasattr(body, 'pose_model'):
        body.pose_model.score_thr = 0.2
        print('RTMO score_thr', body.pose_model.score_thr)
    meta = {"backend": backend, "device": device, "providers": list(providers), "mode": "balanced", "model": "RTMO-m"}
    (LOGS / "rtmo_backend.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return body, meta


def bbox_from_kpts(kpts, scores, thr=0.3):
    pts = kpts[scores > thr]
    if len(pts) < 3:
        return None
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return [float(x1), float(y1), float(x2), float(y2)]


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = aa + bb - inter
    return inter / den if den > 0 else 0.0


class SimpleTracker:
    def __init__(self, max_age=20, iou_thr=0.2):
        self.max_age = max_age
        self.iou_thr = iou_thr
        self.next_id = 1
        self.tracks = {}  # id -> {bbox, age, kpts, scores, last}

    def update(self, detections):
        # detections: list of (bbox, kpts, scores)
        assigned = set()
        used_det = set()
        # greedy match
        pairs = []
        for tid, tr in self.tracks.items():
            for i, (bbox, _, _) in enumerate(detections):
                if bbox is None:
                    continue
                pairs.append((iou(tr["bbox"], bbox), tid, i))
        pairs.sort(reverse=True)
        for ov, tid, i in pairs:
            if ov < self.iou_thr or tid in assigned or i in used_det:
                continue
            bbox, kpts, scores = detections[i]
            self.tracks[tid].update(bbox=bbox, kpts=kpts, scores=scores, age=0)
            assigned.add(tid)
            used_det.add(i)
        for tid in list(self.tracks):
            if tid not in assigned:
                self.tracks[tid]["age"] += 1
                if self.tracks[tid]["age"] > self.max_age:
                    del self.tracks[tid]
        live = []
        for i, (bbox, kpts, scores) in enumerate(detections):
            if i in used_det or bbox is None:
                if i in used_det:
                    # find tid
                    for tid in assigned:
                        tr = self.tracks.get(tid)
                        if tr is not None and tr["bbox"] == bbox:
                            live.append((tid, kpts, scores, bbox))
                            break
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = dict(bbox=bbox, kpts=kpts, scores=scores, age=0)
            live.append((tid, kpts, scores, bbox))
        return live


def draw_skeleton(image, kpts, scores, color=(0, 255, 255), thr=0.3):
    out = image
    for a, b in COCO_EDGES:
        if scores[a] >= thr and scores[b] >= thr:
            pa = (int(kpts[a][0]), int(kpts[a][1]))
            pb = (int(kpts[b][0]), int(kpts[b][1]))
            cv2.line(out, pa, pb, color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(kpts):
        if scores[i] >= thr:
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    return out


def parse_rtmo(output, image):
    """Normalize rtmlib return values to list of (kpts 17x2, scores 17)."""
    if output is None:
        return []
    if isinstance(output, tuple) and len(output) >= 2:
        kpts, scores = output[0], output[1]
    else:
        kpts, scores = output, None
    kpts = np.asarray(kpts)
    if kpts.size == 0:
        return []
    if kpts.ndim == 2:
        kpts = kpts[None, ...]
    if scores is None:
        if kpts.shape[-1] >= 3:
            scores = kpts[..., 2]
            kpts = kpts[..., :2]
        else:
            scores = np.ones(kpts.shape[:2], dtype=np.float32)
    else:
        scores = np.asarray(scores)
        if scores.ndim == 1:
            scores = scores[None, ...]
        if kpts.shape[-1] >= 3:
            kpts = kpts[..., :2]
    people = []
    for i in range(len(kpts)):
        sc = scores[i]
        if sc.ndim > 1:
            sc = sc.reshape(-1)[:17]
        kp = kpts[i][:17, :2]
        if float(np.max(sc)) < 0.05 or float(np.max(np.abs(kp))) < 1.0:
            continue
        people.append((kp.astype(np.float32), sc.astype(np.float32)))
    return people


def process_clip(body, row, save_overlay=True):
    src = Path(row["clip_path"])
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print("cannot open", src)
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker = SimpleTracker()
    records = []  # frame, id, kpts, scores, bbox
    overlay_frames = []
    fidx = 0
    max_people = 0
    infer_stride = 2 if fps >= 20 else 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if infer_stride > 1 and (fidx % infer_stride) != 0:
            fidx += 1
            continue
        try:
            raw = body(frame)
        except Exception as exc:
            print("RTMO failed on", src, "frame", fidx, exc)
            raw = None
        people = parse_rtmo(raw, frame)
        dets = []
        for kp, sc in people:
            bbox = bbox_from_kpts(kp, sc)
            if bbox is not None:
                dets.append((bbox, kp, sc))
        live = tracker.update(dets)
        max_people = max(max_people, len(live))
        vis = frame.copy()
        for tid, kp, sc, bbox in live:
            records.append({
                "frame": fidx,
                "track_id": int(tid),
                "keypoints": kp.tolist(),
                "scores": sc.tolist(),
                "bbox": bbox,
            })
            vis = draw_skeleton(vis, kp, sc)
            cv2.putText(vis, f"ID {tid}", (int(bbox[0]), max(0, int(bbox[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        if save_overlay and (fidx % max(1, int(fps)) == 0 or fidx in (0, 10, 20)):
            overlay_frames.append(vis)
        fidx += 1
    cap.release()

    out_dir = SKELETONS / row["split"] / row["clip_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "tracks.json"
    raw_path.write_text(json.dumps({
        "clip": row,
        "fps": fps,
        "n_frames": fidx,
        "max_people": max_people,
        "records": records,
    }, ensure_ascii=False), encoding="utf-8")

    # Build per-track sequences of length T_LEN.
    by_id = {}
    for rec in records:
        by_id.setdefault(rec["track_id"], []).append(rec)
    sequences = []
    for tid, recs in by_id.items():
        recs = sorted(recs, key=lambda r: r["frame"])
        frames_idx = [r["frame"] for r in recs]
        if len(recs) < T_LEN // 2:
            continue
        # interpolate missing frames between min and max
        fmap = {r["frame"]: r for r in recs}
        lo, hi = frames_idx[0], frames_idx[-1]
        for start in range(lo, hi - T_LEN + 2, STRIDE):
            window = []
            ok = 0
            for t in range(start, start + T_LEN):
                if t in fmap:
                    window.append(fmap[t])
                    ok += 1
                else:
                    window.append(None)
            if ok < T_LEN * 0.6:
                continue
            # fill gaps with nearest
            kpts = np.zeros((T_LEN, 17, 2), dtype=np.float32)
            scores = np.zeros((T_LEN, 17), dtype=np.float32)
            last = None
            for i, rec in enumerate(window):
                if rec is not None:
                    last = rec
                if last is None:
                    continue
                kpts[i] = np.asarray(last["keypoints"], dtype=np.float32)
                scores[i] = np.asarray(last["scores"], dtype=np.float32)
            sequences.append({
                "track_id": tid,
                "start_frame": start,
                "person_action": row["person_action"],
                "clip_label": row["clip_label"],
                "alarm_label": int(row["alarm_label"]) if str(row["alarm_label"]).isdigit() else 0,
                "split": row["split"],
                "clip_id": row["clip_id"],
                "keypoints": kpts.tolist(),
                "scores": scores.tolist(),
            })
    seq_path = out_dir / "sequences.json"
    seq_path.write_text(json.dumps(sequences), encoding="utf-8")

    if overlay_frames:
        sheet = overlay_frames[:6]
        # resize to same height
        h = 240
        thumbs = []
        for im in sheet:
            scale = h / im.shape[0]
            thumbs.append(cv2.resize(im, (int(im.shape[1] * scale), h)))
        cv2.imwrite(str(SAMPLES / "skeletons" / f"{row['clip_id']}.jpg"), cv2.hconcat(thumbs))
        cv2.imwrite(str(out_dir / "overlay_sample.jpg"), overlay_frames[min(1, len(overlay_frames) - 1)])

    summary = {
        "clip_id": row["clip_id"],
        "n_frames": fidx,
        "n_records": len(records),
        "n_tracks": len(by_id),
        "max_people": max_people,
        "n_sequences": len(sequences),
    }
    print(summary)
    return summary


def main():
    ensure_dirs()
    (SAMPLES / "skeletons").mkdir(parents=True, exist_ok=True)
    clips = SPLITS / "clips.csv"
    if not clips.exists():
        print("Missing", clips, "run prepare_clips.py first")
        return 1
    body, meta = load_rtmo()
    summaries = []
    with clips.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        print(f"[{i+1}/{len(rows)}] {row['clip_id']}")
        s = process_clip(body, row)
        if s:
            summaries.append(s)
    (LOGS / "skeleton_extract.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print("done", len(summaries), "clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
