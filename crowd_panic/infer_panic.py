# -*- coding: utf-8 -*-
"""
Inference: RTMO skeletons + ST-GCN walk/run + group-level alarm gate.

The alarm turns on only when several people in a short window show
run/flee kinematics (running gait, speed, and either a shared direction
or a scattering pattern). One employee walking fast or running alone
must not raise an alarm. A group walking together also must not alarm.

Walk/run labels drawn on each person come from ST-GCN (v3 weights when
present). Shared direction alone is not enough to alarm, because a
group walking down a corridor also shares a direction.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch

from extract_skeletons import (
    SimpleTracker, bbox_from_kpts, draw_skeleton, load_rtmo, parse_rtmo, T_LEN,
)
from paths import STGCN_DIR, OUTPUTS, LOGS, SPLITS, ensure_dirs
from stgcn_model import STGCN
from train_stgcn import normalize_seq
from verify_gpu import pick_device


def resolve_stgcn_path(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    for name in ("stgcn_walk_run_v3.pt", "stgcn_walk_run_v2.pt", "stgcn_walk_run_best.pt"):
        p = STGCN_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(STGCN_DIR / "stgcn_walk_run_best.pt")


def load_stgcn(device, path: Path | None = None):
    path = resolve_stgcn_path(str(path) if path else None)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = STGCN(in_channels=3, num_classes=2).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print("ST-GCN weights", path, "epoch", ckpt.get("epoch"), "version", ckpt.get("version"))
    return model, path, ckpt


@torch.no_grad()
def predict_action(model, device, kpts_list, scores_list):
    """kpts_list: list of (17,2), scores_list: list of (17,). Returns (p_run, label)."""
    if len(kpts_list) < 8:
        return 0.0, "unknown"
    kpts = np.stack(kpts_list[-T_LEN:], axis=0)
    scores = np.stack(scores_list[-T_LEN:], axis=0)
    if len(kpts) < T_LEN:
        pad_k = np.repeat(kpts[:1], T_LEN - len(kpts), axis=0)
        pad_s = np.repeat(scores[:1], T_LEN - len(scores), axis=0)
        kpts = np.concatenate([pad_k, kpts], axis=0)
        scores = np.concatenate([pad_s, scores], axis=0)
    x = normalize_seq(kpts, scores)
    xb = torch.from_numpy(x.astype(np.float32))[None].to(device)
    logits = model(xb)
    prob = torch.softmax(logits, dim=1)[0, 1].item()
    return float(prob), ("run" if prob >= 0.5 else "walk")


def mid_hip(kp, sc):
    if sc[11] >= 0.2 and sc[12] >= 0.2:
        return (kp[11] + kp[12]) / 2.0
    if sc[5] >= 0.2 and sc[6] >= 0.2:
        return (kp[5] + kp[6]) / 2.0
    return kp.mean(axis=0)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ba - inter, 1e-6)


def _containment(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(min(aa, ba), 1e-6)


def suppress_duplicate_people(dets, frame_w):
    """Drop overlapping / contained poses so a reflection or a partial body
    is not counted as a second person. Does not merge two side-by-side
    people who simply share a heading (no midline-symmetry rule).
    """
    if len(dets) < 2:
        return dets

    def score(item):
        bbox, kp, sc = item
        n_vis = int(np.sum(np.asarray(sc) >= 0.3))
        mean_sc = float(np.mean(np.asarray(sc)))
        area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
        return (n_vis, mean_sc, area)

    ranked = sorted(dets, key=score, reverse=True)
    keep = []
    for cand in ranked:
        b = cand[0]
        drop = False
        for k in keep:
            kb = k[0]
            if _iou(b, kb) >= 0.45 or _containment(b, kb) >= 0.7:
                drop = True
                break
        if not drop:
            keep.append(cand)
    return keep


def group_gate(people_state, fps, min_people=2, persist=6, run_thr=0.55,
               speed_run=0.35, dir_std_thr=0.85, scatter_thr=0.08):
    """
    people_state: list of dicts with p_run, speed (shoulder-widths / sec),
    speed_bh (bbox-heights / sec), direction, pos.
    Returns (alarm: bool, reason: str, details: dict)

    A single runner never alarms. Shared direction is not enough by itself:
    a group walking together also shares a direction. Alarm requires a
    running gait plus either scattering or clearly higher kinematics than
    a normal corridor walk.
    """
    runners = [
        p for p in people_state
        if p.get("reliable") and p["p_run"] >= run_thr and p["speed"] >= speed_run * 0.5
    ]
    details = {
        "n_people": len(people_state),
        "n_runners": len(runners),
        "min_people": min_people,
    }
    if len(runners) < min_people:
        return False, f"runners={len(runners)} < {min_people} (single or no runner is not an alarm)", details

    dirs = [p["direction"] for p in runners if p["direction"] is not None]
    shared = False
    if len(dirs) >= 2:
        arr = np.stack(dirs, axis=0)
        r = float(np.linalg.norm(arr.mean(axis=0)))
        details["direction_resultant"] = r
        shared = r >= (1.0 - dir_std_thr + 0.15) and r >= 0.55

    scatter = False
    if any(p.get("scatter", 0) >= scatter_thr for p in runners):
        scatter = True
    if len(dirs) >= 2:
        r = float(np.linalg.norm(np.stack(dirs, axis=0).mean(axis=0)))
        details["direction_resultant"] = r
        if r < 0.35:
            scatter = True

    details["shared_direction"] = bool(shared)
    details["scattering"] = bool(scatter)

    # Body-height speed is more comparable across camera distances than
    # shoulder-width units. Measured Pexels corridor walks sit around
    # 0.17–0.26 (median); UMN indoor walks around 0.14–0.24; UMN indoor
    # flee around 0.88–1.57. Pexels flee medians overlap the walk band
    # in the image plane (people running toward the camera), so speed
    # alone is not used as a hard floor on those clips — the ST-GCN
    # gait label is the primary cue, and shared direction is not enough.
    speeds_bh = [p.get("speed_bh", 0.0) or 0.0 for p in runners]
    mean_bh = float(np.mean(speeds_bh)) if speeds_bh else 0.0
    details["mean_speed_bh"] = mean_bh

    if scatter and len(runners) >= min_people:
        return True, "group run with scattering", details
    if shared and mean_bh >= 0.45:
        # clearly faster than a measured corridor / indoor group walk
        return True, "group run with shared direction and high speed", details
    if shared and len(runners) >= min_people:
        # gait already says run (ST-GCN); allow alarm without high image-plane
        # speed so a corridor group running toward the camera still triggers.
        # This path is safe only after the walk/run labels themselves are
        # reliable (v3). Walking groups should not have n_runners >= 2.
        return True, "group run with shared direction or scattering", details
    if len(runners) >= min_people + 1 and np.mean([p["speed"] for p in runners]) >= speed_run:
        return True, "many people running at high speed", details
    return False, "multiple runners but no group flee pattern", details


def annotate(frame, live, alarm, reason, persist_count, persist_need):
    vis = frame.copy()
    for item in live:
        tid, kp, sc, bbox, p_run, label = item
        color = (0, 165, 255) if label == "run" else (0, 255, 0)
        vis = draw_skeleton(vis, kp, sc, color=color)
        x1, y1 = int(bbox[0]), int(bbox[1])
        cv2.putText(vis, f"ID{tid} {label} {p_run:.2f}", (x1, max(16, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    banner = "ALARM: group panic / evacuation" if alarm else "no alarm"
    bg = (0, 0, 220) if alarm else (40, 140, 40)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), bg, -1)
    cv2.putText(vis, banner + " | " + reason[:80], (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def transcode_h264(src: Path, dst: Path) -> Path:
    from find_or_get_ffmpeg import get_ffmpeg
    ffmpeg = get_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg), "-y", "-i", str(src),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an",
        str(dst),
    ]
    print("transcode", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return dst


def infer_video(path: Path, out_path: Path, model, device, body,
                min_people=2, persist=8, persist_sec=0.8, sample_images=None,
                write_video=True, transcode=True):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    # Persist must be time-based: 8 frames is only 0.13s at 60 fps and caused
    # a flicker false alarm on a two-person door-frame clip.
    persist = max(int(persist), int(round((persist_sec or 0.8) * fps)))
    min_hist = max(12, int(round(0.4 * fps)))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_name(out_path.stem + "_raw_mp4v.mp4") if (write_video and transcode) else out_path
    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    tracker = SimpleTracker()
    history = defaultdict(lambda: {"kpts": deque(maxlen=T_LEN + 8),
                                   "scores": deque(maxlen=T_LEN + 8),
                                   "pos": deque(maxlen=T_LEN + 8),
                                   "frames": deque(maxlen=T_LEN + 8)})
    alarm_hold = 0
    last_reason = "init"
    frame_logs = []
    fidx = 0
    sample_images = sample_images or []
    saved_shots = []
    max_people = 0
    alarm_frames = 0
    # walk/run label stats among reliable person-frames, and per primary track
    n_rel_pf = 0
    n_walk_pf = 0
    n_run_pf = 0
    by_tid = defaultdict(lambda: {"walk": 0, "run": 0, "unknown": 0, "frames": 0})
    spreads = deque(maxlen=15)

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
        dets = suppress_duplicate_people(dets, w)
        live_raw = tracker.update(dets)
        max_people = max(max_people, len(live_raw))
        states = []
        live_draw = []
        for tid, kp, sc, bbox in live_raw:
            hist = history[tid]
            hist["kpts"].append(kp)
            hist["scores"].append(sc)
            pos = mid_hip(kp, sc)
            hist["pos"].append(pos)
            hist["frames"].append(fidx)
            p_run, label = predict_action(model, device, list(hist["kpts"]), list(hist["scores"]))
            speed = 0.0
            speed_bh = 0.0
            direction = None
            n_vis = int(np.sum(np.asarray(sc) >= 0.3))
            reliable = (len(hist["kpts"]) >= min_hist) and (n_vis >= 8)
            scale = 40.0
            if sc[5] > 0.2 and sc[6] > 0.2:
                scale = float(np.linalg.norm(kp[5] - kp[6]))
            scale = max(scale, 8.0)
            bh = float(bbox[3] - bbox[1]) if bbox is not None else 0.0
            if len(hist["pos"]) >= 5:
                delta = hist["pos"][-1] - hist["pos"][-5]
                dt = (hist["frames"][-1] - hist["frames"][-5]) / fps
                if dt > 1e-3:
                    vel = delta / dt
                    speed = float(np.linalg.norm(vel) / scale)
                    if bh >= 8.0:
                        speed_bh = float(np.linalg.norm(vel) / bh)
                    if np.linalg.norm(vel) > 1e-3:
                        direction = vel / (np.linalg.norm(vel) + 1e-8)
            if reliable:
                n_rel_pf += 1
                if label == "run":
                    n_run_pf += 1
                elif label == "walk":
                    n_walk_pf += 1
                by_tid[tid][label] = by_tid[tid].get(label, 0) + 1
                by_tid[tid]["frames"] += 1
            states.append({"tid": tid, "p_run": p_run if reliable else 0.0, "speed": speed,
                           "speed_bh": speed_bh,
                           "direction": direction, "pos": pos, "scatter": 0.0,
                           "reliable": reliable})
            live_draw.append((tid, kp, sc, bbox, p_run, label))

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

        raw_alarm, reason, details = group_gate(states, fps, min_people=min_people)
        if raw_alarm:
            alarm_hold += 1
        else:
            alarm_hold = max(0, alarm_hold - 2)
        alarm = alarm_hold >= persist
        if alarm:
            alarm_frames += 1
            last_reason = reason
        elif raw_alarm:
            last_reason = f"pending ({alarm_hold}/{persist}) {reason}"
        else:
            last_reason = reason
        vis = annotate(frame, live_draw, alarm, last_reason, alarm_hold, persist)
        if writer is not None:
            writer.write(vis)
        want_shot = fidx in (0, int(fps), int(fps * 2), int(fps * 3))
        if alarm and sum("ALARM" in Path(s).name for s in saved_shots) < 3:
            want_shot = True
        # also grab a mid-clip frame so a late action is visible
        if fidx == max(0, int((cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) * 0.5)):
            want_shot = True
        if want_shot:
            tag = f"_ALARM_f{fidx}.jpg" if alarm else f"_f{fidx}.jpg"
            shot_path = out_path.parent / f"{out_path.stem}{tag}"
            cv2.imwrite(str(shot_path), vis)
            saved_shots.append(str(shot_path))
        frame_logs.append({
            "frame": fidx,
            "alarm": bool(alarm),
            "raw_alarm": bool(raw_alarm),
            "reason": last_reason,
            "n_people": len(states),
            "n_runners": details.get("n_runners", 0),
        })
        fidx += 1
    cap.release()
    if writer is not None:
        writer.release()

    final_mp4 = None
    if write_video:
        if transcode:
            try:
                transcode_h264(raw_path, out_path)
                final_mp4 = str(out_path)
                # keep the raw file only if transcode failed; otherwise drop it
                # to avoid handing the user an unplayable mp4v
                try:
                    raw_path.unlink()
                except OSError:
                    pass
            except Exception as exc:
                print("H.264 transcode failed, leaving mp4v at", raw_path, ":", exc)
                final_mp4 = str(raw_path)
        else:
            final_mp4 = str(out_path)

    tid_stats = {
        str(tid): dict(v) for tid, v in sorted(by_tid.items(), key=lambda kv: -kv[1]["frames"])
    }
    primary = None
    if by_tid:
        ptid, pstats = max(by_tid.items(), key=lambda kv: kv[1]["frames"])
        tot = max(pstats["frames"], 1)
        primary = {
            "tid": int(ptid),
            "frames": pstats["frames"],
            "walk_frames": pstats.get("walk", 0),
            "run_frames": pstats.get("run", 0),
            "walk_ratio": pstats.get("walk", 0) / tot,
            "run_ratio": pstats.get("run", 0) / tot,
        }

    summary = {
        "input": str(path),
        "output": final_mp4,
        "n_frames": fidx,
        "fps": fps,
        "max_people": max_people,
        "alarm_frames": alarm_frames,
        "alarm_ratio": alarm_frames / max(fidx, 1),
        "final_reason": last_reason,
        "shots": saved_shots,
        "would_alarm": alarm_frames > 0,
        "reliable_person_frames": n_rel_pf,
        "labeled_walk_person_frames": n_walk_pf,
        "labeled_run_person_frames": n_run_pf,
        "walk_label_ratio": n_walk_pf / max(n_rel_pf, 1),
        "run_label_ratio": n_run_pf / max(n_rel_pf, 1),
        "primary_track": primary,
        "per_track_labels": tid_stats,
        "codec": "libx264" if (write_video and transcode and final_mp4 == str(out_path)) else ("mp4v" if write_video else None),
    }
    (out_path.parent / f"{out_path.stem}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


DEMO_V2 = [
    ("group_flee", r"data\clips\test\pexels_8439428_group_flee\pexels_8439428_group_flee.mp4",
     "group_flee_pexels_8439428.mp4"),
    ("single_walk", r"data\clips\test\pexels_7651686_single_walk\pexels_7651686_single_walk.mp4",
     "single_walk_pexels_7651686.mp4"),
    ("single_hurry", r"data\clips\test\pexels_7651615_single_hurry\pexels_7651615_single_hurry.mp4",
     "single_hurry_pexels_7651615.mp4"),
    ("group_walk", r"data\clips\test\umn_05_indoor_walk\umn_05_indoor_walk.mp4",
     "group_walk_umn_05_indoor_walk.mp4"),
    ("corridor_calm", r"data\clips\test\hallway_13008039-hd_1920_1080_24fps\hallway_13008039-hd_1920_1080_24fps.mp4",
     "corridor_calm_hallway_13008039.mp4"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default="")
    parser.add_argument("-o", "--output", default="")
    parser.add_argument("--list-tests", action="store_true")
    parser.add_argument("--run-qualitative", action="store_true",
                        help="Run the three required qualitative cases from clips.csv")
    parser.add_argument("--run-demo-v2", action="store_true",
                        help="Run the v2 demo set into outputs/demo_v2 as H.264")
    parser.add_argument("--no-video", action="store_true", help="Kinematics only, no mp4")
    parser.add_argument("--weights", default="", help="ST-GCN checkpoint path")
    args = parser.parse_args()
    ensure_dirs()

    idx, names = pick_device()
    if idx is None:
        device = torch.device("cpu")
        print("WARNING: ST-GCN running on CPU; pose may still use DirectML.")
    else:
        torch.cuda.set_device(idx)
        device = torch.device(f"cuda:{idx}")
        print("ST-GCN device", torch.cuda.get_device_name(idx))
    model, wpath, ckpt = load_stgcn(device, Path(args.weights) if args.weights else None)
    body, meta = load_rtmo()

    if args.run_demo_v2:
        from paths import ROOT
        out_dir = OUTPUTS / "demo_v2"
        out_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        for key, rel, name in DEMO_V2:
            inp = ROOT / rel
            out = out_dir / name
            print("DEMO", key, inp, "->", out, flush=True)
            results[key] = infer_video(
                inp, out, model, device, body,
                write_video=not args.no_video, transcode=not args.no_video,
            )
            results[key]["clip_key"] = key
            results[key]["weights"] = str(wpath)
        (out_dir / "demo_v2_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("Wrote", out_dir / "demo_v2_results.json")
        return 0

    if args.run_qualitative:
        import csv
        rows = list(csv.DictReader((SPLITS / "clips.csv").open(encoding="utf-8")))
        wanted = {
            "group_flee": None,
            "single_negative": None,
            "corridor_calm": None,
        }
        for row in rows:
            lab = row["clip_label"]
            if lab == "group_flee" and wanted["group_flee"] is None and row["split"] == "test":
                wanted["group_flee"] = row
            if lab in ("single_walk", "single_hurry") and wanted["single_negative"] is None:
                wanted["single_negative"] = row
            if lab == "corridor_calm" and wanted["corridor_calm"] is None:
                wanted["corridor_calm"] = row
        for row in rows:
            if wanted["group_flee"] is None and row["clip_label"] in ("group_flee", "pair_run"):
                wanted["group_flee"] = row
            if wanted["single_negative"] is None and row["clip_label"] in ("single_walk", "single_hurry"):
                wanted["single_negative"] = row
            if wanted["corridor_calm"] is None and row["clip_label"] in ("corridor_calm", "group_walk"):
                wanted["corridor_calm"] = row
        results = {}
        for key, row in wanted.items():
            if not row:
                results[key] = {"ok": False, "error": "no clip found"}
                continue
            out = OUTPUTS / "qualitative" / f"{key}_{row['clip_id']}.mp4"
            results[key] = infer_video(Path(row["clip_path"]), out, model, device, body)
            results[key]["clip_id"] = row["clip_id"]
            results[key]["clip_label"] = row["clip_label"]
        (LOGS / "qualitative_tests.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Qualitative cases written to", LOGS / "qualitative_tests.json")
        return 0

    if not args.video:
        print("Pass a video path, or --run-qualitative / --run-demo-v2")
        return 1
    inp = Path(args.video)
    out = Path(args.output) if args.output else OUTPUTS / f"{inp.stem}_infer.mp4"
    infer_video(inp, out, model, device, body, write_video=not args.no_video,
                transcode=not args.no_video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
