# -*- coding: utf-8 -*-
"""Rebuild skeleton sequences from tracks.json using observed frames, not raw frame IDs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from paths import SKELETONS, LOGS, ensure_dirs

T_LEN = 32
STRIDE = 8


def sequences_from_records(records, clip_meta):
    by_id = {}
    for rec in records:
        by_id.setdefault(rec["track_id"], []).append(rec)
    sequences = []
    for tid, recs in by_id.items():
        recs = sorted(recs, key=lambda r: r["frame"])
        if len(recs) < 16:
            continue
        # Slide over the observed timeline (already maybe subsampled).
        for start in range(0, len(recs) - 16 + 1, STRIDE):
            window = recs[start:start + T_LEN]
            kpts = np.zeros((T_LEN, 17, 2), dtype=np.float32)
            scores = np.zeros((T_LEN, 17), dtype=np.float32)
            for i, rec in enumerate(window):
                kpts[i] = np.asarray(rec["keypoints"], dtype=np.float32)
                scores[i] = np.asarray(rec["scores"], dtype=np.float32)
            if len(window) < T_LEN:
                kpts[len(window):] = kpts[len(window) - 1]
                scores[len(window):] = scores[len(window) - 1]
            sequences.append({
                "track_id": tid,
                "start_frame": window[0]["frame"],
                "n_obs": len(window),
                "person_action": clip_meta.get("person_action"),
                "clip_label": clip_meta.get("clip_label"),
                "alarm_label": int(clip_meta["alarm_label"]) if str(clip_meta.get("alarm_label", "")).isdigit() else 0,
                "split": clip_meta.get("split"),
                "clip_id": clip_meta.get("clip_id"),
                "keypoints": kpts.tolist(),
                "scores": scores.tolist(),
            })
    return sequences


def main():
    ensure_dirs()
    n_files = 0
    n_seq = 0
    counts = {}
    for path in SKELETONS.glob("*/*/tracks.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        clip = data.get("clip") or {}
        seqs = sequences_from_records(data.get("records") or [], clip)
        out = path.with_name("sequences.json")
        out.write_text(json.dumps(seqs), encoding="utf-8")
        n_files += 1
        n_seq += len(seqs)
        key = (clip.get("split"), clip.get("person_action"))
        counts[key] = counts.get(key, 0) + len(seqs)
        print(path.parent.name, "seqs", len(seqs), "tracks", len({r["track_id"] for r in data.get("records") or []}))
    summary = {"files": n_files, "sequences": n_seq, "by_split_action": {str(k): v for k, v in counts.items()}}
    (LOGS / "rebuild_sequences.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
