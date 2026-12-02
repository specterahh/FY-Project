# -*- coding: utf-8 -*-
import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(r"C:\Users\spect\Desktop\Folder\FY Project\crowd_panic\data\skeletons")
OUT = Path(r"C:\Users\spect\Desktop\Folder\FY Project\crowd_panic\logs\gate_measure\gait_features.json")

CLIPS = [
    ("test", "pexels_7651686_single_walk", "walk"),
    ("train", "pexels_7252270_single_walk", "walk"),
    ("train", "pexels_7652109_single_walk", "walk"),
    ("val", "pexels_14569532_single_walk", "walk"),
    ("test", "pexels_7651615_single_hurry", "walk"),
    ("test", "pexels_8439428_group_flee", "run"),
    ("train", "pexels_8935555_group_flee", "run"),
    ("val", "pexels_6281850_pair_run", "run"),
    ("train", "pexels_6429455_pair_run", "run"),
    ("test", "umn_05_indoor_walk", "walk"),
    ("test", "umn_05_indoor_flee", "run"),
    ("test", "umn_08_indoor_walk", "walk"),
    ("test", "umn_08_indoor_flee", "run"),
]


def mid(kp, sc, a, b, thr=0.2):
    if sc[a] >= thr and sc[b] >= thr:
        return (kp[a] + kp[b]) / 2.0, True
    return None, False


def dom_freq(sig, tsec):
    sig = np.asarray(sig, dtype=np.float64)
    tsec = np.asarray(tsec, dtype=np.float64)
    m = np.isfinite(sig) & np.isfinite(tsec)
    if m.sum() < 8:
        return None
    sig, t0 = sig[m], tsec[m]
    if t0[-1] - t0[0] < 0.4:
        return None
    order = np.argsort(t0)
    t0, sig = t0[order], sig[order]
    dt = np.median(np.diff(t0))
    if dt <= 1e-4:
        return None
    fs = 1.0 / dt
    n = len(sig)
    sig = sig - sig.mean()
    spec = np.abs(np.fft.rfft(sig * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= 0.7) & (freqs <= 4.5)
    if not np.any(band) or spec[band].max() < 1e-10:
        return None
    return float(freqs[band][int(np.argmax(spec[band]))])


def feat_track(frames, fps):
    frames = sorted(frames, key=lambda r: r["frame"])
    hips, ankles_y, knees_flex, bh, ts = [], [], [], [], []
    for r in frames:
        kp, sc = r["kpts"], r["scores"]
        n_vis = int(np.sum(sc >= 0.3))
        if n_vis < 8:
            continue
        hip, ok = mid(kp, sc, 11, 12)
        if not ok:
            hip, ok = mid(kp, sc, 5, 6)
        if not ok:
            continue
        vis = kp[sc >= 0.2]
        if len(vis) < 4:
            continue
        height = float(vis[:, 1].max() - vis[:, 1].min())
        if height < 8:
            continue
        hips.append(hip)
        bh.append(height)
        ts.append(r["frame"])
        flex = []
        for k, h, a in ((13, 11, 15), (14, 12, 16)):
            if sc[k] >= 0.2 and sc[h] >= 0.2 and sc[a] >= 0.2:
                v1 = kp[h] - kp[k]
                v2 = kp[a] - kp[k]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 1 and n2 > 1:
                    c = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
                    flex.append(math.degrees(math.acos(c)))
        knees_flex.append(np.mean(flex) if flex else np.nan)
        ay = [kp[a][1] for a in (15, 16) if sc[a] >= 0.2]
        ankles_y.append(np.mean(ay) if ay else np.nan)
    if len(hips) < 8:
        return None
    hips = np.asarray(hips)
    bh = np.asarray(bh)
    ts = np.asarray(ts, dtype=np.float64)
    t = ts / max(fps, 1e-3)
    y = hips[:, 1] / np.maximum(bh, 8)
    x = np.arange(len(y))
    resid = y - np.polyval(np.polyfit(x, y, 1), x)
    bounce = float(np.std(resid))
    dt = np.diff(t)
    dhip = np.diff(hips, axis=0)
    inst = [np.linalg.norm(dhip[i]) / d / max(bh[i], 8) for i, d in enumerate(dt) if d > 1e-3]
    speed_bh = float(np.median(inst)) if inst else 0.0
    dlog = np.diff(np.log(np.maximum(bh, 8))) / np.maximum(dt, 1e-3)
    scale_rate = float(np.median(np.abs(dlog))) if len(dlog) else 0.0
    v_comb = math.hypot(speed_bh, scale_rate)
    flex = np.asarray(knees_flex, dtype=np.float64)
    flex = flex[np.isfinite(flex)]
    return {
        "n": int(len(hips)),
        "bounce": bounce,
        "speed_bh": speed_bh,
        "scale_rate": scale_rate,
        "v_comb": v_comb,
        "cad_hip": dom_freq(resid, t),
        "cad_ank": dom_freq(ankles_y, t),
        "knee_flex_med": float(np.median(flex)) if len(flex) else None,
        "knee_flex_p10": float(np.percentile(flex, 10)) if len(flex) else None,
        "mean_bh": float(np.mean(bh)),
        "dur": float(t[-1] - t[0]),
    }


def load_tracks(split, clip_id):
    p = ROOT / split / clip_id / "tracks.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    fps = float(data.get("fps") or 25.0)
    recs = data.get("records") or []
    by = defaultdict(list)
    for r in recs:
        tid = r.get("tid", r.get("track_id", r.get("id")))
        kp = r.get("keypoints", r.get("kpts", r.get("kp")))
        sc = r.get("scores", r.get("score", r.get("sc")))
        fr = r.get("frame", r.get("fidx", r.get("t")))
        if tid is None or kp is None or sc is None or fr is None:
            continue
        kp = np.asarray(kp, dtype=np.float64)
        sc = np.asarray(sc, dtype=np.float64)
        if kp.ndim == 1:
            kp = kp.reshape(-1, 2)
        by[int(tid)].append({"frame": int(fr), "kpts": kp, "scores": sc})
    return by, fps


def pct(xs, q):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return None
    return float(np.percentile(xs, q))


def main():
    # peek one record
    by, fps = load_tracks("test", "pexels_7651686_single_walk")
    print("7651686 tracks", len(by), "fps", fps, "lens", {k: len(v) for k, v in by.items()})

    report = []
    print(f"{'clip':40s} lab ntrk bounce_p50 speed_bh_p50 scale_p50 vcomb_p50 cad_hip_p50 knee_p10")
    for split, cid, lab in CLIPS:
        by, fps = load_tracks(split, cid)
        feats = []
        for tid, frames in by.items():
            f = feat_track(frames, fps)
            if f:
                f["tid"] = tid
                feats.append(f)
        rec = {
            "clip_id": cid,
            "split": split,
            "label": lab,
            "fps": fps,
            "n_tracks_used": len(feats),
            "bounce_p50": pct([f["bounce"] for f in feats], 50),
            "bounce_p90": pct([f["bounce"] for f in feats], 90),
            "speed_bh_p50": pct([f["speed_bh"] for f in feats], 50),
            "scale_rate_p50": pct([f["scale_rate"] for f in feats], 50),
            "v_comb_p50": pct([f["v_comb"] for f in feats], 50),
            "v_comb_p90": pct([f["v_comb"] for f in feats], 90),
            "cad_hip_p50": pct([f["cad_hip"] for f in feats], 50),
            "cad_ank_p50": pct([f["cad_ank"] for f in feats], 50),
            "knee_flex_med_p50": pct([f["knee_flex_med"] for f in feats], 50),
            "knee_flex_p10_p50": pct([f["knee_flex_p10"] for f in feats], 50),
            "tracks": feats,
        }
        report.append(rec)
        print(
            f"{cid:40s} {lab:4s} {len(feats):3d} "
            f"{rec['bounce_p50'] and round(rec['bounce_p50'],4)} "
            f"{rec['speed_bh_p50'] and round(rec['speed_bh_p50'],3)} "
            f"{rec['scale_rate_p50'] and round(rec['scale_rate_p50'],3)} "
            f"{rec['v_comb_p50'] and round(rec['v_comb_p50'],3)} "
            f"{rec['cad_hip_p50'] and round(rec['cad_hip_p50'],2)} "
            f"{rec['knee_flex_p10_p50'] and round(rec['knee_flex_p10_p50'],1)}"
        )
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
