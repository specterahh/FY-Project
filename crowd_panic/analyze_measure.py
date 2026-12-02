# -*- coding: utf-8 -*-
"""Summarize gate_measure raw jsons: p_run and speed (shoulder and body-height)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\spect\Desktop\Folder\FY Project\crowd_panic\logs\gate_measure")

def pct(xs, qs=(10,25,50,75,90,95)):
    if not xs:
        return {f"p{q}": None for q in qs}
    arr = np.asarray(xs, dtype=np.float64)
    return {f"p{q}": float(np.percentile(arr, q)) for q in qs}

def main():
    rows = []
    for p in sorted(ROOT.glob("*_raw.json")):
        clip_id = p.name.replace("_raw.json", "")
        data = json.loads(p.read_text(encoding="utf-8"))
        rel = [r for r in data.get("person_frames", []) if r.get("reliable")]
        speeds = []
        speeds_bh = []
        pruns = []
        for r in rel:
            speeds.append(r["speed"])
            bh = r.get("bh") or 0.0
            scale = r.get("scale") or 0.0
            # speed is ||vel||/shoulder; body-height units: ||vel||/bh = speed * scale / bh
            if bh >= 8.0 and scale > 0:
                speeds_bh.append(r["speed"] * scale / bh)
            pruns.append(r["p_run"])
        rec = {
            "clip_id": clip_id,
            "n_frames": data.get("n_frames"),
            "wh": [data.get("width"), data.get("height")],
            "max_people": data.get("max_people"),
            "would_alarm": data.get("would_alarm"),
            "alarm_frames": data.get("alarm_frames"),
            "alarm_ratio": data.get("alarm_ratio"),
            "n_reliable": len(rel),
            "speed_sh": pct(speeds),
            "speed_bh": pct(speeds_bh),
            "p_run": pct(pruns),
            "frac_prun_ge": {
                "0.50": (sum(1 for x in pruns if x >= 0.50) / len(pruns)) if pruns else None,
                "0.55": (sum(1 for x in pruns if x >= 0.55) / len(pruns)) if pruns else None,
                "0.70": (sum(1 for x in pruns if x >= 0.70) / len(pruns)) if pruns else None,
                "0.80": (sum(1 for x in pruns if x >= 0.80) / len(pruns)) if pruns else None,
                "0.85": (sum(1 for x in pruns if x >= 0.85) / len(pruns)) if pruns else None,
            },
        }
        rows.append(rec)
        print(
            f"{clip_id:40s} alarm={str(rec['would_alarm']):5s} "
            f"{rec['alarm_frames']}/{rec['n_frames']} "
            f"p_run p50={rec['p_run']['p50'] and round(rec['p_run']['p50'],3)} "
            f"p90={rec['p_run']['p90'] and round(rec['p_run']['p90'],3)} "
            f"spd_sh p50={rec['speed_sh']['p50'] and round(rec['speed_sh']['p50'],3)} "
            f"p90={rec['speed_sh']['p90'] and round(rec['speed_sh']['p90'],3)} "
            f"spd_bh p50={rec['speed_bh']['p50'] and round(rec['speed_bh']['p50'],3)} "
            f"p90={rec['speed_bh']['p90'] and round(rec['speed_bh']['p90'],3)} "
            f"frac>=0.5={rec['frac_prun_ge']['0.50'] and round(rec['frac_prun_ge']['0.50'],3)} "
            f">=0.8={rec['frac_prun_ge']['0.80'] and round(rec['frac_prun_ge']['0.80'],3)}"
        )
    out = ROOT / "analyze_partial.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", out)

if __name__ == "__main__":
    main()
