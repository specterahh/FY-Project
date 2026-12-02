# -*- coding: utf-8 -*-
"""
Retrain ST-GCN walk/run with domain-balanced sampling.

The v1 best checkpoint (epoch 1) was trained on clip-level labels whose
run class is dominated by figshare/wiki evacuation clips (1091 / 1200
train-run sequences). Many of those evacuations are people walking.
Pexels corridor walking had only 37 train sequences and is 100% predicted
as run even on stored training-style windows — including the train clips
themselves. This v2 trainer:

- keeps the same model and window format
- up-weights scarce, clearly-labelled Pexels walk / Pexels run / UMN run
- down-weights evac (figshare/wiki) sequences whose gait label is noisy
- selects the best epoch by a core-domain score, not raw val acc
  (raw val acc is dominated by UMN walk)
- writes stgcn_walk_run_v2.pt and does NOT overwrite v1 best unless
  the caller later decides the new weights are better
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from paths import STGCN_DIR, LOGS, ensure_dirs
from stgcn_model import STGCN
from train_stgcn import ACTION_TO_CLASS, CLASS_NAMES, SeqDataset, list_sequences, normalize_seq
from verify_gpu import pick_device


def domain_of(clip_id: str) -> str:
    cid = (clip_id or "").lower()
    if cid.startswith("umn_"):
        return "umn"
    if cid.startswith("pexels_"):
        return "pexels"
    if cid.startswith("figshare_") or cid.startswith("wiki_"):
        return "evac"
    return "other"


def group_of(s: dict) -> str:
    return f"{domain_of(s.get('clip_id', ''))}_{s.get('person_action', '?')}"


@torch.no_grad()
def evaluate_detailed(model, items, device, batch_size=32):
    model.eval()
    loader = DataLoader(SeqDataset(items, augment=False), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    # We need clip_id; SeqDataset returns (x, y, clip_id)
    recs = []
    for xb, yb, cids in loader:
        xb = xb.to(device)
        logits = model(xb)
        prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        y = yb.numpy()
        if isinstance(cids, torch.Tensor):
            cids = [str(x) for x in cids.tolist()]
        for i in range(len(y)):
            recs.append({
                "clip_id": cids[i],
                "y": int(y[i]),
                "pred": int(pred[i]),
                "p_run": float(prob[i]),
                "group": f"{domain_of(cids[i])}_{'run' if int(y[i]) == 1 else 'walk'}",
            })

    def pack(subset, name):
        if not subset:
            return {f"{name}_n": 0, f"{name}_acc": None, f"{name}_frac_pred_run": None}
        acc = sum(1 for r in subset if r["pred"] == r["y"]) / len(subset)
        frac = sum(1 for r in subset if r["pred"] == 1) / len(subset)
        return {f"{name}_n": len(subset), f"{name}_acc": acc, f"{name}_frac_pred_run": frac}

    y_all = [r["y"] for r in recs]
    p_all = [r["pred"] for r in recs]
    cm = np.zeros((2, 2), dtype=np.int64)
    for t, p in zip(y_all, p_all):
        cm[int(t), int(p)] += 1
    acc = (cm[0, 0] + cm[1, 1]) / max(cm.sum(), 1)
    tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    out = {
        "n": len(recs),
        "acc": float(acc),
        "precision_run": float(prec),
        "recall_run": float(rec),
        "f1_run": float(f1),
        "confusion": cm.tolist(),
    }
    buckets = {
        "pexels_walk": [r for r in recs if r["group"] == "pexels_walk"],
        "pexels_run": [r for r in recs if r["group"] == "pexels_run"],
        "umn_walk": [r for r in recs if r["group"] == "umn_walk"],
        "umn_run": [r for r in recs if r["group"] == "umn_run"],
        "evac_run": [r for r in recs if r["group"] == "evac_run"],
    }
    for name, subset in buckets.items():
        out.update(pack(subset, name))

    # Core score: must get corridor walk AND corridor/pair run right,
    # while still not collapsing UMN walk/flee contrast.
    parts = []
    for key in ("pexels_walk_acc", "pexels_run_acc", "umn_walk_acc", "umn_run_acc"):
        if out[key] is not None:
            parts.append(out[key])
    out["core_score"] = float(np.mean(parts)) if parts else float(acc)
    return out


def sampling_weight(s: dict, group_counts: Counter) -> float:
    """
    Equalize expected draws across core groups; keep evac but down-weight.
    """
    g = group_of(s)
    n = max(group_counts[g], 1)
    # Target share: pexels_walk, pexels_run, umn_walk, umn_run get equal mass.
    # evac_run is useful context but noisy — 0.25 of one core group.
    if g == "evac_run" or g.endswith("_?") or g.startswith("other_"):
        target = 0.25
    else:
        target = 1.0
    return target / n


def main():
    ensure_dirs()
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    idx, names = pick_device()
    if idx is None:
        print("GPU not available. Refusing to fake a long CPU train.")
        return 2
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    print("Training v2 on", torch.cuda.get_device_name(idx), "devices", names)

    train_items = list_sequences("train")
    val_items = list_sequences("val")
    test_items = list_sequences("test")
    print(f"sequences train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    tr_groups = Counter(group_of(s) for s in train_items)
    va_groups = Counter(group_of(s) for s in val_items)
    print("train groups", dict(tr_groups))
    print("val groups", dict(va_groups))

    weights = [sampling_weight(s, tr_groups) for s in train_items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)

    train_loader = DataLoader(SeqDataset(train_items, augment=True), batch_size=32,
                              sampler=sampler, num_workers=0)
    model = STGCN(in_channels=3, num_classes=2, dropout=0.4).to(device)

    # Class weights on the *effective* sampled distribution, not raw counts.
    # Still slightly emphasize walk so we do not flip corridor walking to run.
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.2, 1.0], dtype=torch.float32, device=device))
    optim = torch.optim.Adam(model.parameters(), lr=8e-4, weight_decay=2e-4)
    epochs = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    out_path = STGCN_DIR / "stgcn_walk_run_v2.pt"
    csv_path = LOGS / "train_metrics_v2.csv"
    history = []
    best_score = -1.0
    best_epoch = None
    best_val = None

    STGCN_DIR.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        fields = [
            "epoch", "train_loss", "train_acc", "seconds",
            "val_acc", "val_f1_run", "core_score",
            "pexels_walk_acc", "pexels_run_acc", "umn_walk_acc", "umn_run_acc",
            "pexels_walk_n", "pexels_run_n", "umn_walk_n", "umn_run_n",
        ]
        cw = csv.DictWriter(cf, fieldnames=fields)
        cw.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            t0 = time.perf_counter()
            running = 0.0
            nbatch = 0
            correct = 0
            total = 0
            for xb, yb, _ in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                optim.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optim.step()
                running += float(loss.item())
                nbatch += 1
                pred = logits.argmax(dim=1)
                correct += int((pred == yb).sum().item())
                total += int(yb.numel())
            scheduler.step()
            val = evaluate_detailed(model, val_items, device)
            row = {
                "epoch": epoch,
                "train_loss": running / max(nbatch, 1),
                "train_acc": correct / max(total, 1),
                "seconds": time.perf_counter() - t0,
                "val_acc": val["acc"],
                "val_f1_run": val["f1_run"],
                "core_score": val["core_score"],
                "pexels_walk_acc": val["pexels_walk_acc"],
                "pexels_run_acc": val["pexels_run_acc"],
                "umn_walk_acc": val["umn_walk_acc"],
                "umn_run_acc": val["umn_run_acc"],
                "pexels_walk_n": val["pexels_walk_n"],
                "pexels_run_n": val["pexels_run_n"],
                "umn_walk_n": val["umn_walk_n"],
                "umn_run_n": val["umn_run_n"],
            }
            history.append({"row": row, "val": val})
            # csv cannot store None
            csv_row = {k: ("" if v is None else v) for k, v in row.items()}
            cw.writerow(csv_row)
            cf.flush()
            print(
                f"epoch {epoch:02d} loss={row['train_loss']:.4f} "
                f"train_acc={row['train_acc']:.3f} val_acc={val['acc']:.3f} "
                f"core={val['core_score']:.3f} "
                f"pexels_walk={val['pexels_walk_acc']} "
                f"pexels_run={val['pexels_run_acc']} "
                f"umn_walk={val['umn_walk_acc']} umn_run={val['umn_run_acc']} "
                f"time={row['seconds']:.1f}s",
                flush=True,
            )
            if val["core_score"] > best_score + 1e-6 or (
                abs(val["core_score"] - best_score) <= 1e-6 and val["acc"] > (best_val or {}).get("acc", -1)
            ):
                best_score = val["core_score"]
                best_epoch = epoch
                best_val = val
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val": val,
                    "class_names": CLASS_NAMES,
                    "device_name": torch.cuda.get_device_name(idx),
                    "torch": torch.__version__,
                    "selection": "core_score",
                    "version": "v2",
                }, out_path)
                print("  saved", out_path, "core_score", best_score, flush=True)

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate_detailed(model, test_items, device)
    # also evaluate key clips on test/val/train stored sequences for the report
    from collections import defaultdict
    by_clip = defaultdict(list)
    for split, bag in (("train", train_items), ("val", val_items), ("test", test_items)):
        for s in bag:
            by_clip[(split, s.get("clip_id"))].append(s)

    def clip_acc(seqs):
        if not seqs:
            return None
        ev = evaluate_detailed(model, seqs, device)
        return ev

    key_ids = [
        "pexels_7651686_single_walk",
        "pexels_7252270_single_walk",
        "pexels_7652109_single_walk",
        "pexels_14569532_single_walk",
        "pexels_7651615_single_hurry",
        "pexels_8439428_group_flee",
        "pexels_8935555_group_flee",
        "pexels_6281850_pair_run",
        "pexels_6429455_pair_run",
    ]
    per_clip = {}
    for split, bag in (("train", train_items), ("val", val_items), ("test", test_items)):
        groups = defaultdict(list)
        for s in bag:
            if s.get("clip_id") in key_ids:
                groups[s["clip_id"]].append(s)
        for cid, seqs in groups.items():
            per_clip[cid] = clip_acc(seqs)
            per_clip[cid]["split"] = split

    result = {
        "ok": True,
        "device": torch.cuda.get_device_name(idx),
        "train_sequences": len(train_items),
        "val_sequences": len(val_items),
        "test_sequences": len(test_items),
        "train_groups": dict(tr_groups),
        "val_groups": dict(va_groups),
        "best_epoch": best_epoch,
        "best_core_score": best_score,
        "best_val": best_val,
        "test": test,
        "per_clip_stored_seqs": per_clip,
        "weights": str(out_path),
        "v1_weights_untouched": str(STGCN_DIR / "stgcn_walk_run_best.pt"),
        "selection": "core_score = mean(pexels_walk, pexels_run, umn_walk, umn_run acc on val)",
    }
    (LOGS / "train_summary_v2.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    torch.save({"model": model.state_dict(), "class_names": CLASS_NAMES, "version": "v2-last",
                "epoch": epochs}, STGCN_DIR / "stgcn_walk_run_v2_last.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
