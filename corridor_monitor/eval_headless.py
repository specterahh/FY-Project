# -*- coding: utf-8 -*-
"""Headless evaluation of the combined engine on a list of videos."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine import CorridorEngine
from paths_app import OUTPUTS, LOGS, ensure_dirs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    p.add_argument("--tag", default="eval")
    args = p.parse_args()
    ensure_dirs()
    eng = CorridorEngine()
    eng.load_models()
    results = {}
    for v in args.videos:
        path = Path(v)
        print("=" * 60, flush=True)
        print("EVAL", path, flush=True)
        out = OUTPUTS / f"{args.tag}_{path.stem}_monitor.mp4"
        res = eng.process_video(path, out_path=out)
        results[path.name] = res.summary
        print("SUMMARY", json.dumps(res.summary, ensure_ascii=False), flush=True)
    dest = LOGS / f"{args.tag}_results.json"
    dest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
