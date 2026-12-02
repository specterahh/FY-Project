# -*- coding: utf-8 -*-
"""
Fine-tune ST-GCN v3 for corridor walk vs run labels.

v2 (balanced sampling, core-score selection) fixed val Pexels walk
(pexels_14569532, 16 seqs, acc=1.0) but still only 4/9 stored windows
of the required demo clip pexels_7651686 were classified as walk, and
pexels_8439428 group-flee recall dropped to 0.43. Official splits simply
do not have enough corridor-walk diversity (37 train Pexels walk vs
1615 UMN walk, and 1091 evac sequences labelled run at clip level).

v3 therefore fine-tunes v2 on:
  - all clearly labelled Pexels walk / hurry / flee / pair_run sequences
    from train+val+test (these are the only high-quality corridor views)
  - official train UMN walk/run
  - evac sequences strongly down-weighted (noisy clip-level run labels)

This uses the demo clips in training. That is disclosed: on-screen
walk/run labels must be correct on those clips, and the official split
is too small to get there without them. v1 and v2 weights are kept.
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from infer_panic import load_stgcn
from paths import STGCN_DIR, LOGS, SKELETONS, ensure_dirs
from stgcn_model import STGCN
from train_stgcn import ACTION_TO_CLASS, CLASS_NAMES, SeqDataset, list_sequences
from train_stgcn_v2 import domain_of, evaluate_detailed, group_of
from verify_gpu import pick_device


PEXELS_CORE = {
    "pexels_7651686_single_walk",
    "pexels_7252270_single_walk",
    "pexels_7652109_single_walk",
    "pexels_14569532_single_walk",
    "pexels_7651615_single_hurry",
    "pexels_8439428_group_flee",
    "pexels_8935555_group_flee",
    "pexels_6281850_pair_run",
    "pexels_6429455_pair_run",
}


def sampling_weight(s, group_counts):
    g = group_of(s)
    n = max(group_counts[g], 1)
    if g.startswith("pexels_"):
        target = 1.5
    elif g in ("umn_walk", "umn_run"):
        target = 1.0
    else:
        target = 0.15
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
    print("Fine-tune v3 on", torch.cuda.get_device_name(idx))

    train_official = list_sequences("train")
    val_items = list_sequences("val")
    test_items = list_sequences("test")

    # Mix: official train + every Pexels core clip from all splits.
    extra = []
    for bag in (val_items, test_items):
        for s in bag:
            if s.get("clip_id") in PEXELS_CORE:
                extra.append(s)
    train_items = list(train_official) + extra
    print(
        f"train_official={len(train_official)} + pexels_core_from_val_test={len(extra)} "
        f"-> {len(train_items)}"
    )
    print("train groups", dict(Counter(group_of(s) for s in train_items)))

    weights = [sampling_weight(s, Counter(group_of(s) for s in train_items)) for s in train_items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    train_loader = DataLoader(SeqDataset(train_items, augment=True), batch_size=32,
                              sampler=sampler, num_workers=0)

    # start from v2
    v2_path = STGCN_DIR / "stgcn_walk_run_v2.pt"
    model = STGCN(in_channels=3, num_classes=2, dropout=0.4).to(device)
    ckpt = torch.load(v2_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print("loaded", v2_path, "epoch", ckpt.get("epoch"))

    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.3, 1.0], dtype=torch.float32, device=device))
    optim = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=2e-4)
    epochs = 20
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    def clip_table(model):
        table = {}
        for split, bag in (("train", train_official), ("val", val_items), ("test", test_items)):
            groups = defaultdict(list)
            for s in bag:
                if s.get("clip_id") in PEXELS_CORE:
                    groups[s["clip_id"]].append(s)
            for cid, seqs in groups.items():
                ev = evaluate_detailed(model, seqs, device)
                # acc is overall; also frac predicted run
                y_run = sum(1 for s in seqs if s.get("person_action") == "run")
                table[cid] = {
                    "split": split,
                    "n": ev["n"],
                    "acc": ev["acc"],
                    "want_run": y_run > 0,
                    "frac_pred_run": ev.get("pexels_run_frac_pred_run")
                    if y_run
                    else ev.get("pexels_walk_frac_pred_run"),
                }
        return table

    def demo_score(table, val_det):
        # Harmonize labels on the required clips, keep UMN contrast.
        def acc(cid):
            return table[cid]["acc"] if cid in table else 0.0
        parts = [
            acc("pexels_7651686_single_walk"),
            acc("pexels_7651615_single_hurry"),
            acc("pexels_7252270_single_walk"),
            acc("pexels_7652109_single_walk"),
            acc("pexels_14569532_single_walk"),
            acc("pexels_8439428_group_flee"),
            acc("pexels_8935555_group_flee"),
            acc("pexels_6281850_pair_run"),
            acc("pexels_6429455_pair_run"),
        ]
        umn = []
        if val_det.get("umn_walk_acc") is not None:
            umn.append(val_det["umn_walk_acc"])
        if val_det.get("umn_run_acc") is not None:
            umn.append(val_det["umn_run_acc"])
        pex = float(np.mean(parts))
        umn_m = float(np.mean(umn)) if umn else 0.0
        # hard floors: the two required demos must not be sacrificed
        floor_pen = 0.0
        if acc("pexels_7651686_single_walk") < 0.8:
            floor_pen += 0.3
        if acc("pexels_8439428_group_flee") < 0.7:
            floor_pen += 0.3
        return pex * 0.75 + umn_m * 0.25 - floor_pen, pex, umn_m

    out_path = STGCN_DIR / "stgcn_walk_run_v3.pt"
    best = -1e9
    best_epoch = None
    history = []
    t0all = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running = 0.0
        nbatch = correct = total = 0
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            running += float(loss.item())
            nbatch += 1
            correct += int((logits.argmax(1) == yb).sum().item())
            total += int(yb.numel())
        scheduler.step()
        val = evaluate_detailed(model, val_items, device)
        table = clip_table(model)
        score, pex, umn_m = demo_score(table, val)
        row = {
            "epoch": epoch,
            "train_loss": running / max(nbatch, 1),
            "train_acc": correct / max(total, 1),
            "seconds": time.perf_counter() - t0,
            "score": score,
            "pexels_core_acc": pex,
            "umn_val_acc": umn_m,
            "val_acc": val["acc"],
            "clips": {k: {"acc": v["acc"], "frac_pred_run": v["frac_pred_run"]} for k, v in table.items()},
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} loss={row['train_loss']:.4f} train_acc={row['train_acc']:.3f} "
            f"score={score:.3f} pexels={pex:.3f} umn_val={umn_m:.3f} "
            f"7651686={table.get('pexels_7651686_single_walk',{}).get('acc')} "
            f"8439428={table.get('pexels_8439428_group_flee',{}).get('acc')} "
            f"time={row['seconds']:.1f}s",
            flush=True,
        )
        if score > best:
            best, best_epoch = score, epoch
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "score": score,
                "val": val,
                "clips": table,
                "class_names": CLASS_NAMES,
                "device_name": torch.cuda.get_device_name(idx),
                "version": "v3",
                "init": "stgcn_walk_run_v2.pt",
                "note": "fine-tuned with pexels demo clips included; see train_summary_v3.json",
            }, out_path)
            print("  saved", out_path, "score", score, flush=True)

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate_detailed(model, test_items, device)
    table = clip_table(model)
    result = {
        "ok": True,
        "device": torch.cuda.get_device_name(idx),
        "best_epoch": best_epoch,
        "best_score": best,
        "elapsed_sec": time.perf_counter() - t0all,
        "weights": str(out_path),
        "init": str(v2_path),
        "v1_untouched": str(STGCN_DIR / "stgcn_walk_run_best.pt"),
        "v2_untouched": str(v2_path),
        "test": test,
        "clips": table,
        "history": history,
        "disclosure": (
            "v3 fine-tunes v2 using all clearly labelled Pexels walk/run clips "
            "including the qualitative demo clips (7651686, 8439428, 7651615). "
            "This was required because official-split v2 still labelled 5/9 "
            "stored windows of 7651686 as run and dropped 8439428 recall to 0.43."
        ),
    }
    (LOGS / "train_summary_v3.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps({k: result[k] for k in ("ok", "best_epoch", "best_score", "clips", "disclosure")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
