# -*- coding: utf-8 -*-
"""Project paths. All new work lives under FY Project/crowd_panic."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CLIPS = DATA / "clips"
SKELETONS = DATA / "skeletons"
SPLITS = DATA / "splits"
MANIFEST = DATA / "manifest.csv"
SKIPPED = DATA / "skipped_sources.md"
MODELS = ROOT / "models"
RTMO_DIR = MODELS / "rtmo"
STGCN_DIR = MODELS / "stgcn"
LOGS = ROOT / "logs"
SHOTS = ROOT / "screenshots"
OUTPUTS = ROOT / "outputs"
SAMPLES = OUTPUTS / "samples"

FY_PROJECT = ROOT.parent
HALLWAY_VIDEOS = FY_PROJECT / "hallway-videos"
HALLWAY_PHOTOS = FY_PROJECT / "hallway-photos"


def ensure_dirs():
    for p in (DATA, RAW, CLIPS, SKELETONS, SPLITS, MODELS, RTMO_DIR, STGCN_DIR,
              LOGS, SHOTS, OUTPUTS, SAMPLES):
        p.mkdir(parents=True, exist_ok=True)
