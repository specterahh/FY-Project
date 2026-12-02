# -*- coding: utf-8 -*-
"""Cut raw videos into labeled clips and make an honest train/val/test split."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2

from paths import RAW, CLIPS, SPLITS, MANIFEST, LOGS, SAMPLES, ensure_dirs

# Published UMN clip lengths and abnormal-start frames, from
# "Dual-channel CNN for efficient abnormal behavior identification..."
# Machine Vision and Applications (2018), Table 2. Transition frames are
# excluded from both the walk and flee sides so labels stay clean.
UMN_CLIPS = [
    # name, n_frames, abnormal_start, scene
    ("umn_01_lawn", 625, 484, "lawn"),
    ("umn_02_lawn", 828, 665, "lawn"),
    ("umn_03_indoor", 549, 303, "indoor"),
    ("umn_04_indoor", 685, 563, "indoor"),
    ("umn_05_indoor", 769, 492, "indoor"),
    ("umn_06_indoor", 579, 450, "indoor"),
    ("umn_07_indoor", 895, 734, "indoor"),
    ("umn_08_indoor", 667, 454, "indoor"),
    ("umn_09_plaza", 658, 551, "plaza"),
    ("umn_10_plaza", 677, 570, "plaza"),
    ("umn_11_plaza", 807, 717, "plaza"),
]

# Hold out entire UMN videos (not frames) for val/test.
UMN_SPLIT = {
    "umn_01_lawn": "train",
    "umn_02_lawn": "val",
    "umn_03_indoor": "train",
    "umn_04_indoor": "val",
    "umn_05_indoor": "test",
    "umn_06_indoor": "train",
    "umn_07_indoor": "train",
    "umn_08_indoor": "test",
    "umn_09_plaza": "train",
    "umn_10_plaza": "val",
    "umn_11_plaza": "test",
}

MARGIN = 15  # frames dropped around the walk/flee boundary

CLIP_FIELDS = [
    "clip_id", "source_id", "source_path", "clip_path", "split",
    "scene", "view_note", "clip_label", "person_action", "alarm_label",
    "n_frames", "fps", "start_frame", "end_frame", "notes",
]


def open_writer():
    path = SPLITS / "clips.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", encoding="utf-8", newline="")
    w = csv.DictWriter(f, fieldnames=CLIP_FIELDS)
    w.writeheader()
    return f, w, path


def save_clip(frames, fps, dest: Path) -> int:
    if not frames:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(
        str(dest), cv2.VideoWriter_fourcc(*"mp4v"), max(float(fps or 25), 1.0), (w, h)
    )
    for im in frames:
        if im.shape[1] != w or im.shape[0] != h:
            im = cv2.resize(im, (w, h))
        vw.write(im)
    vw.release()
    return len(frames)


def save_contact_sheet(frames, dest: Path, max_thumbs=8):
    if not frames:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    idxs = [int(i * (len(frames) - 1) / max(max_thumbs - 1, 1)) for i in range(max_thumbs)]
    thumbs = []
    for i in idxs:
        im = frames[min(i, len(frames) - 1)]
        thumbs.append(cv2.resize(im, (160, 120)))
    sheet = cv2.hconcat(thumbs)
    cv2.imwrite(str(dest), sheet)


def prepare_umn(writer) -> None:
    src = RAW / "umn" / "Crowd-Activity-All.avi"
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open UMN video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    expected = sum(c[1] for c in UMN_CLIPS)
    log = {"file": str(src), "fps": fps, "total_frames": total, "expected_frames": expected}
    print(f"UMN frames={total} expected={expected} fps={fps}")

    # Read all frames once. 24 MB / ~7.7k frames is small.
    all_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        all_frames.append(frame)
    cap.release()
    log["frames_read"] = len(all_frames)
    (LOGS / "umn_probe.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    if abs(len(all_frames) - expected) > 30:
        print("WARNING: UMN frame count differs from the published table. "
              "Clips will still use the published lengths from the start, "
              "and leftover frames will be logged.")

    offset = 0
    leftover_note = ""
    for name, n_frames, abn, scene in UMN_CLIPS:
        chunk = all_frames[offset:offset + n_frames]
        if len(chunk) < 40:
            print("skip short/missing", name, "got", len(chunk))
            offset += n_frames
            continue
        walk_end = max(0, min(len(chunk), abn - MARGIN))
        flee_start = min(len(chunk), abn + MARGIN)
        walk_frames = chunk[:walk_end]
        flee_frames = chunk[flee_start:]
        split = UMN_SPLIT[name]
        view = "indoor foyer / elevated camera" if scene == "indoor" else f"{scene} elevated camera"
        for kind, fr, start, end, clip_label, action, alarm in (
            ("walk", walk_frames, 0, walk_end, "group_walk", "walk", 0),
            ("flee", flee_frames, flee_start, flee_start + len(flee_frames), "group_flee", "run", 1),
        ):
            if len(fr) < 16:
                continue
            clip_id = f"{name}_{kind}"
            dest = CLIPS / split / clip_id / f"{clip_id}.mp4"
            save_clip(fr, fps, dest)
            save_contact_sheet(fr, SAMPLES / "clips" / f"{clip_id}.jpg")
            writer.writerow({
                "clip_id": clip_id,
                "source_id": "umn_crowd_activity_all",
                "source_path": str(src),
                "clip_path": str(dest),
                "split": split,
                "scene": scene,
                "view_note": view,
                "clip_label": clip_label,
                "person_action": action,
                "alarm_label": alarm,
                "n_frames": len(fr),
                "fps": f"{fps:.3f}",
                "start_frame": offset + start,
                "end_frame": offset + end,
                "notes": "UMN published ground-truth start used with a 15-frame margin",
            })
        offset += n_frames
    if offset < len(all_frames):
        leftover_note = f"Leftover frames: {len(all_frames) - offset}"
        print(leftover_note)
        log["leftover_frames"] = len(all_frames) - offset
        (LOGS / "umn_probe.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


PEXELS_LABEL = {
    "7651686": ("single_walk", "walk", 0, "test", "single person walking, alarm must stay off"),
    "7652109": ("single_walk", "walk", 0, "train", "single person walking, alarm must stay off"),
    "14569532": ("single_walk", "walk", 0, "val", "single person walking, alarm must stay off"),
    "7651615": ("single_hurry", "walk", 0, "test", "single person walking/hurrying with documents, alarm must stay off"),
    "7252270": ("single_walk", "walk", 0, "train", "single person walking, alarm must stay off"),
    "6281850": ("pair_run", "run", 1, "val", "two people running in a hallway; group gate may alarm"),
    "6429455": ("pair_run", "run", 1, "train", "two people running in a hallway; group gate may alarm"),
    "8439428": ("group_flee", "run", 1, "test", "students running in a hallway; should alarm"),
    "8935555": ("group_flee", "run", 1, "train", "students running in a hallway; should alarm"),
}


def iter_video_frames(path: Path, max_frames=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Downscale very large stock footage for training clips.
        h, w = frame.shape[:2]
        if max(h, w) > 1280:
            scale = 1280 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        frames.append(frame)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return fps, frames


def prepare_folder(writer, folder: Path, label_fn):
    if not folder.exists():
        return
    for src in sorted(folder.iterdir()):
        if src.suffix.lower() not in {".mp4", ".m4v", ".mov", ".avi", ".webm", ".mkv"}:
            continue
        meta = label_fn(src)
        if not meta:
            continue
        clip_id, split, clip_label, action, alarm, scene, view, notes = meta
        fps, frames = iter_video_frames(src, max_frames=480)
        if len(frames) < 16:
            print("skip too short", src, len(frames))
            continue
        dest = CLIPS / split / clip_id / f"{clip_id}.mp4"
        save_clip(frames, fps, dest)
        save_contact_sheet(frames, SAMPLES / "clips" / f"{clip_id}.jpg")
        writer.writerow({
            "clip_id": clip_id,
            "source_id": src.stem,
            "source_path": str(src),
            "clip_path": str(dest),
            "split": split,
            "scene": scene,
            "view_note": view,
            "clip_label": clip_label,
            "person_action": action,
            "alarm_label": alarm,
            "n_frames": len(frames),
            "fps": f"{fps:.3f}",
            "start_frame": 0,
            "end_frame": len(frames),
            "notes": notes,
        })
        print("clip", clip_id, "frames", len(frames), "split", split, "label", clip_label)


def pexels_meta(src: Path):
    vid = src.stem.replace("pexels_", "")
    if vid not in PEXELS_LABEL:
        return None
    clip_label, action, alarm, split, notes = PEXELS_LABEL[vid]
    return (f"pexels_{vid}_{clip_label}", split, clip_label, action, alarm,
            "hallway/office", "indoor hallway or office corridor stock footage", notes)


# Figshare indoor evacuations: group-positive candidates. Split by filename
# so the same incident does not leak across sets.
FIGSHARE_SPLIT = {
    "2010USAHighSchoolFireAlarm": "train",
    "2013PalmBeachMiddleSchoolEvacuationAlarmDuringConcert": "val",
    "2014TennesseeUniversityFireAlarmEvacuation": "test",
    "2017CollegeAlarm": "train",
    "2012VancouverHotelroomAlarm": "train",
    "2017OttawaIkeaEvacuationAlarm": "val",
    "2017StratfordFireShoppingCentre": "test",
    "2014HoustonFireRetailShop": "train",
    "2003WestWarwickFireNightclub": "train",
    "2009EdinburghFireNightclub": "val",
    "2011NorthamptonNightclubEvacuationCrush": "test",
    "2013SantaMariaFireNightclubKiss": "train",
    "2012NewYorkCitySubwayEvacuation": "train",
    "2013MoscowSubwayEvacuationFireSmoke": "val",
    "2014TorontoSubwayEvacuation": "test",
    "2013NewYorkCitySubwayEvacuation": "train",
    "2016LondonUndergroundTrainEvacuation": "val",
    "2017NewYorkEvacuationPennStation": "test",
    "2014SanJoseAirportEvacuation": "train",
    "2014TelAvivAirportEvacuationBombAlarm": "val",
    "2013AucklandAirportEvacuation": "test",
    "2016ChurchFireAlarm": "train",
    "2017LondonFireBuilding": "val",
}


def figshare_meta(src: Path):
    stem = src.stem
    split = "train"
    for key, sp in FIGSHARE_SPLIT.items():
        if stem.startswith(key):
            split = sp
            break
    return (f"figshare_{stem}", split, "group_flee", "run", 1,
            "real-world indoor/building evacuation",
            "phone or CCTV, reviewed later if pose extraction finds too few people",
            "CC BY 4.0 Evacuation Videos Database; initial label is group evacuation")


def hallway_meta(src: Path):
    # Existing thesis hallway footage is mostly empty or calm corridor.
    # Use a stable split by filename.
    name = src.stem
    bucket = sum(ord(c) for c in name) % 10
    split = "train" if bucket < 6 else ("val" if bucket < 8 else "test")
    return (f"hallway_{name}", split, "corridor_calm", "none", 0,
            "office hallway",
            "existing FY Project hallway footage (Pixabay/Pexels)",
            "alarm-negative corridor context; person_action=none if empty")


def prepare_wikimedia(writer):
    folder = RAW / "wikimedia"
    if not folder.exists():
        return

    def meta(src: Path):
        name = src.stem.lower()
        split = "train"
        label, action, alarm = "review", "unknown", ""
        if "evac" in name or "simulacro" in name or "drill" in name:
            label, action, alarm = "group_flee", "run", 1
        return (f"wiki_{src.stem[:80]}", split, label, action, alarm,
                "open-license video", "Wikimedia Commons",
                "label assigned from title keywords; check contact sheet")

    prepare_folder(writer, folder, meta)


def main():
    ensure_dirs()
    f, writer, path = open_writer()
    prepare_umn(writer)
    prepare_folder(writer, RAW / "pexels", pexels_meta)
    prepare_folder(writer, RAW / "figshare", figshare_meta)
    prepare_folder(writer, RAW / "fy_hallway" / "video", hallway_meta)
    prepare_wikimedia(writer)
    f.close()
    # summary
    n = 0
    counts = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n += 1
            key = (row["split"], row["clip_label"])
            counts[key] = counts.get(key, 0) + 1
    print("Wrote", n, "clips to", path)
    for k, v in sorted(counts.items()):
        print(" ", k, v)


if __name__ == "__main__":
    main()
