# -*- coding: utf-8 -*-
"""
Measure per-person kinematics and the current group-gate decisions.
Does not write videos. Used to set gate thresholds from real distributions.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch

from extract_skeletons import SimpleTracker, bbox_from_kpts, load_rtmo, parse_rtmo, T_LEN
from infer_panic import (
    group_gate,
    load_stgcn,
    mid_hip,
    predict_action,
)
from paths import SPLITS, LOGS, ensure_dirs
from verify_gpu import pick_device


# Clips used to set / validate the gate. All group_walk; all single_walk/hurry;
# the required group_flee demo; a few extra flee/pair/calm references.
WANTED_IDS = {
    # group walking (all splits — train for distribution, val/test for decisions)
    "umn_01_lawn_walk",
    "umn_02_lawn_walk",
    "umn_03_indoor_walk",
    "umn_04_indoor_walk",
    "umn_05_indoor_walk",
    "umn_06_indoor_walk",
    "umn_07_indoor_walk",
    "umn_08_indoor_walk",
    "umn_09_plaza_walk",
    "umn_10_plaza_walk",
    "umn_11_plaza_walk",
    # singles
    "pexels_14569532_single_walk",
    "pexels_7252270_single_walk",
    "pexels_7651615_single_hurry",
    "pexels_7651686_single_walk",
    "pexels_7652109_single_walk",
    # must-keep positive
    "pexels_8439428_group_flee",
    "pexels_8935555_group_flee",
    # UMN flee counterparts for walk-vs-flee contrast (known hard / low-res)
    "umn_04_indoor_flee",
    "umn_05_indoor_flee",
    "umn_08_indoor_flee",
    # pair run (labeled positive)
    "pexels_6281850_pair_run",
    "pexels_6429455_pair_run",
    # calm corridor
    "hallway_13008039-hd_1920_1080_24fps",
}


def measure_video(path: Path, model, device, body):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    persist_sec = 0.8
    persist = max(8, int(round(persist_sec * fps)))
    min_hist = max(12, int(round(0.4 * fps)))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = SimpleTracker()
    history = defaultdict(lambda: {
        "kpts": deque(maxlen=T_LEN + 8),
        "scores": deque(maxlen=T_LEN + 8),
        "pos": deque(maxlen=T_LEN + 8),
        "frames": deque(maxlen=T_LEN + 8),
    })
    spreads = deque(maxlen=15)
    alarm_hold = 0
    fidx = 0
    max_people = 0
    alarm_frames = 0
    raw_alarm_frames = 0
    person_frames = []
    frame_rows = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        people = parse_rtmo(body(frame), frame)
        dets = []
        for kp, sc in people:
            bbox = bbox_from_kpts(kp, sc)
            if bbox is not None:
                dets.append((bbox, kp, sc))
        live_raw = tracker.update(dets)
        max_people = max(max_people, len(live_raw))
        states = []
        recs = []
        for tid, kp, sc, bbox in live_raw:
            hist = history[tid]
            hist["kpts"].append(kp)
            hist["scores"].append(sc)
            pos = mid_hip(kp, sc)
            hist["pos"].append(pos)
            hist["frames"].append(fidx)
            p_run, label = predict_action(model, device, list(hist["kpts"]), list(hist["scores"]))
            speed = 0.0
            direction = None
            n_vis = int(np.sum(np.asarray(sc) >= 0.3))
            mean_sc = float(np.mean(np.asarray(sc)))
            reliable = (len(hist["kpts"]) >= min_hist) and (n_vis >= 8)
            scale = 40.0
            if sc[5] > 0.2 and sc[6] > 0.2:
                scale = float(np.linalg.norm(kp[5] - kp[6]))
            scale = max(scale, 8.0)
            if len(hist["pos"]) >= 5:
                delta = hist["pos"][-1] - hist["pos"][-5]
                dt = (hist["frames"][-1] - hist["frames"][-5]) / fps
                if dt > 1e-3:
                    vel = delta / dt
                    speed = float(np.linalg.norm(vel) / scale)
                    if np.linalg.norm(vel) > 1e-3:
                        direction = vel / (np.linalg.norm(vel) + 1e-8)
            bw = float(bbox[2] - bbox[0]) if bbox is not None else 0.0
            bh = float(bbox[3] - bbox[1]) if bbox is not None else 0.0
            rec = {
                "frame": fidx,
                "tid": int(tid),
                "p_run": float(p_run),
                "p_run_gated": float(p_run if reliable else 0.0),
                "speed": float(speed),
                "n_vis": int(n_vis),
                "mean_sc": mean_sc,
                "reliable": bool(reliable),
                "label": label,
                "scale": float(scale),
                "bx": float(bbox[0]) if bbox is not None else None,
                "by": float(bbox[1]) if bbox is not None else None,
                "bw": bw,
                "bh": bh,
                "px": float(pos[0]),
                "py": float(pos[1]),
                "dx": float(direction[0]) if direction is not None else None,
                "dy": float(direction[1]) if direction is not None else None,
            }
            recs.append(rec)
            person_frames.append(rec)
            states.append({
                "tid": tid,
                "p_run": p_run if reliable else 0.0,
                "speed": speed,
                "direction": direction,
                "pos": pos,
                "scatter": 0.0,
                "reliable": reliable,
            })

        scatter_val = 0.0
        if len(states) >= 2:
            pos = np.stack([s["pos"] for s in states], axis=0)
            diag = float(np.hypot(w, h))
            spread = float(np.mean(np.linalg.norm(pos - pos.mean(axis=0), axis=1)) / max(diag, 1.0))
            spreads.append(spread)
            if len(spreads) >= 8:
                scatter_val = spread - float(np.mean(list(spreads)[:5]))
                for s in states:
                    s["scatter"] = scatter_val
        else:
            spreads.clear()

        raw_alarm, reason, details = group_gate(states, fps, min_people=2)
        if raw_alarm:
            alarm_hold += 1
            raw_alarm_frames += 1
        else:
            alarm_hold = max(0, alarm_hold - 2)
        alarm = alarm_hold >= persist
        if alarm:
            alarm_frames += 1
        frame_rows.append({
            "frame": fidx,
            "n_people": len(states),
            "n_reliable": sum(1 for s in states if s["reliable"]),
            "n_runners": int(details.get("n_runners", 0)),
            "raw_alarm": bool(raw_alarm),
            "alarm": bool(alarm),
            "reason": reason,
            "shared": bool(details.get("shared_direction", False)),
            "scattering": bool(details.get("scattering", False)),
            "dir_r": details.get("direction_resultant"),
            "scatter": float(scatter_val),
        })
        fidx += 1

    cap.release()
    return {
        "input": str(path),
        "n_frames": fidx,
        "fps": fps,
        "width": w,
        "height": h,
        "persist": persist,
        "max_people": max_people,
        "alarm_frames": alarm_frames,
        "raw_alarm_frames": raw_alarm_frames,
        "alarm_ratio": alarm_frames / max(fidx, 1),
        "would_alarm": alarm_frames > 0,
        "person_frames": person_frames,
        "frames": frame_rows,
    }


def percentile(xs, q):
    if not xs:
        return None
    arr = np.asarray(xs, dtype=np.float64)
    return float(np.percentile(arr, q))


def summarize_clip(meta, meas):
    rel = [p for p in meas["person_frames"] if p["reliable"]]
    speeds = [p["speed"] for p in rel]
    pruns = [p["p_run"] for p in rel]
    # per-track median speed / p_run among reliable frames
    by_tid = defaultdict(list)
    for p in rel:
        by_tid[p["tid"]].append(p)
    tracks = []
    for tid, rows in by_tid.items():
        tracks.append({
            "tid": tid,
            "n": len(rows),
            "med_speed": percentile([r["speed"] for r in rows], 50),
            "p90_speed": percentile([r["speed"] for r in rows], 90),
            "med_p_run": percentile([r["p_run"] for r in rows], 50),
            "p90_p_run": percentile([r["p_run"] for r in rows], 90),
            "mean_n_vis": float(np.mean([r["n_vis"] for r in rows])),
        })
    return {
        "clip_id": meta["clip_id"],
        "split": meta["split"],
        "clip_label": meta["clip_label"],
        "alarm_label": meta["alarm_label"],
        "n_frames": meas["n_frames"],
        "fps": meas["fps"],
        "wh": [meas["width"], meas["height"]],
        "max_people": meas["max_people"],
        "current_alarm_frames": meas["alarm_frames"],
        "current_raw_alarm_frames": meas["raw_alarm_frames"],
        "current_alarm_ratio": meas["alarm_ratio"],
        "current_would_alarm": meas["would_alarm"],
        "n_reliable_person_frames": len(rel),
        "n_tracks_reliable": len(tracks),
        "speed_p10": percentile(speeds, 10),
        "speed_p25": percentile(speeds, 25),
        "speed_p50": percentile(speeds, 50),
        "speed_p75": percentile(speeds, 75),
        "speed_p90": percentile(speeds, 90),
        "speed_p95": percentile(speeds, 95),
        "p_run_p50": percentile(pruns, 50),
        "p_run_p75": percentile(pruns, 75),
        "p_run_p90": percentile(pruns, 90),
        "frac_p_run_ge_055": (sum(1 for x in pruns if x >= 0.55) / len(pruns)) if pruns else None,
        "frac_p_run_ge_070": (sum(1 for x in pruns if x >= 0.70) / len(pruns)) if pruns else None,
        "frac_p_run_ge_080": (sum(1 for x in pruns if x >= 0.80) / len(pruns)) if pruns else None,
        "tracks": tracks,
    }


def main():
    ensure_dirs()
    out_dir = LOGS / "gate_measure"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((SPLITS / "clips.csv").open(encoding="utf-8")))
    todo = [r for r in rows if r["clip_id"] in WANTED_IDS]
    # stable order: label then split then id
    order = {"group_flee": 0, "pair_run": 1, "group_walk": 2, "single_hurry": 3,
             "single_walk": 4, "corridor_calm": 5}
    todo.sort(key=lambda r: (order.get(r["clip_label"], 9), r["split"], r["clip_id"]))

    idx, names = pick_device()
    if idx is None:
        device = torch.device("cpu")
        print("WARNING: ST-GCN on CPU")
    else:
        torch.cuda.set_device(idx)
        device = torch.device(f"cuda:{idx}")
        print("ST-GCN device", torch.cuda.get_device_name(idx))
    model = load_stgcn(device)
    body, meta = load_rtmo()
    print(f"Measuring {len(todo)} clips")

    summaries = []
    for i, row in enumerate(todo, 1):
        clip_path = Path(row["clip_path"])
        print(f"[{i}/{len(todo)}] {row['split']} {row['clip_label']} {row['clip_id']}", flush=True)
        if not clip_path.exists():
            print("  MISSING", clip_path, flush=True)
            summaries.append({"clip_id": row["clip_id"], "error": "missing"})
            continue
        meas = measure_video(clip_path, model, device, body)
        meas_out = {k: v for k, v in meas.items()}
        raw_path = out_dir / f"{row['clip_id']}_raw.json"
        raw_path.write_text(json.dumps(meas_out, ensure_ascii=False), encoding="utf-8")
        summ = summarize_clip(row, meas)
        summaries.append(summ)
        print(
            f"  frames={summ['n_frames']} max_people={summ['max_people']} "
            f"would_alarm={summ['current_would_alarm']} "
            f"alarm_frames={summ['current_alarm_frames']} "
            f"speed_p50={summ['speed_p50']} speed_p90={summ['speed_p90']} "
            f"p_run_p50={summ['p_run_p50']} p_run_p90={summ['p_run_p90']}",
            flush=True,
        )

    (out_dir / "summaries.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Wrote", out_dir / "summaries.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
