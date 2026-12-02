# -*- coding: utf-8 -*-
"""Train ST-GCN walk/run classifier on extracted skeleton sequences."""
from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from paths import SKELETONS, STGCN_DIR, LOGS, ensure_dirs
from stgcn_model import STGCN
from verify_gpu import pick_device

ACTION_TO_CLASS = {"walk": 0, "run": 1}
CLASS_NAMES = ["walk", "run"]


def list_sequences(split: str):
    items = []
    root = SKELETONS / split
    if not root.exists():
        return items
    for seq_file in root.glob("*/sequences.json"):
        seqs = json.loads(seq_file.read_text(encoding="utf-8"))
        for s in seqs:
            action = s.get("person_action")
            if action not in ACTION_TO_CLASS:
                continue
            items.append(s)
    return items


def normalize_seq(kpts, scores):
    """kpts (T,17,2), scores (T,17) -> (3,T,17) with hip-centered, scale-normalized coords."""
    kpts = np.asarray(kpts, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    t, v, _ = kpts.shape
    # mid-hip (11, 12); fall back to mid-shoulder (5,6) then image-like mean
    hip = (kpts[:, 11, :] + kpts[:, 12, :]) / 2.0
    hip_score = np.minimum(scores[:, 11], scores[:, 12])
    sh = (kpts[:, 5, :] + kpts[:, 6, :]) / 2.0
    center = hip.copy()
    weak = hip_score < 0.2
    center[weak] = sh[weak]
    kpts = kpts - center[:, None, :]
    # scale by median shoulder-hip distance
    scale = np.linalg.norm(sh - hip, axis=1)
    scale = np.median(scale[scale > 1e-3]) if np.any(scale > 1e-3) else 1.0
    scale = max(float(scale), 1.0)
    kpts = kpts / scale
    x = np.concatenate([kpts, scores[..., None]], axis=-1)  # (T,17,3)
    return x.transpose(2, 0, 1)  # (3,T,17)


class SeqDataset(Dataset):
    def __init__(self, items, augment=False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        s = self.items[idx]
        x = normalize_seq(s["keypoints"], s["scores"])
        if self.augment:
            if random.random() < 0.5:
                x = x.copy()
                x[0] *= -1  # horizontal flip in normalized coords
                # swap left/right joints: 1-2, 3-4, 5-6, 7-8, 9-10, 11-12, 13-14, 15-16
                swap = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
                x = x[:, :, swap]
            if random.random() < 0.5:
                x = x.copy()
                x[:2] += np.random.normal(0, 0.02, size=x[:2].shape).astype(np.float32)
            if random.random() < 0.3:
                # time shift by rolling a few frames
                shift = random.randint(-3, 3)
                x = np.roll(x, shift, axis=1)
        y = ACTION_TO_CLASS[s["person_action"]]
        return torch.from_numpy(x.astype(np.float32)), y, s["clip_id"]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    cm = np.zeros((2, 2), dtype=np.int64)
    for xb, yb, _ in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb).argmax(dim=1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
        for t, p in zip(yb.cpu().numpy(), pred.cpu().numpy()):
            cm[int(t), int(p)] += 1
    acc = correct / max(total, 1)
    # precision/recall for run class (1)
    tp = cm[1, 1]; fp = cm[0, 1]; fn = cm[1, 0]
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {"acc": acc, "precision_run": prec, "recall_run": rec, "f1_run": f1,
            "n": total, "confusion": cm.tolist()}


def main():
    ensure_dirs()
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    idx, names = pick_device()
    if idx is None:
        print("GPU not available. Refusing to fake a long CPU train.")
        (LOGS / "train_refused.json").write_text(
            json.dumps({"ok": False, "reason": "GPU not available"}, indent=2),
            encoding="utf-8",
        )
        return 2
    os.environ.setdefault("HIP_VISIBLE_DEVICES", str(idx) if len(names) == 1 else os.environ.get("HIP_VISIBLE_DEVICES", ""))
    torch.cuda.set_device(idx)
    device = torch.device(f"cuda:{idx}")
    print("Training on", torch.cuda.get_device_name(idx), "devices", names)

    train_items = list_sequences("train")
    val_items = list_sequences("val")
    test_items = list_sequences("test")
    print(f"sequences train={len(train_items)} val={len(val_items)} test={len(test_items)}")
    if len(train_items) < 20:
        print("Not enough training sequences. Check skeleton extraction.")
        (LOGS / "train_refused.json").write_text(
            json.dumps({"ok": False, "reason": "too few sequences",
                        "counts": [len(train_items), len(val_items), len(test_items)]}, indent=2),
            encoding="utf-8",
        )
        return 3

    train_loader = DataLoader(SeqDataset(train_items, augment=True), batch_size=32,
                              shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(SeqDataset(val_items, augment=False), batch_size=32,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(SeqDataset(test_items, augment=False), batch_size=32,
                             shuffle=False, num_workers=0)

    model = STGCN(in_channels=3, num_classes=2).to(device)
    # Count class weights
    n0 = sum(1 for s in train_items if s["person_action"] == "walk")
    n1 = sum(1 for s in train_items if s["person_action"] == "run")
    w0 = len(train_items) / max(2 * n0, 1)
    w1 = len(train_items) / max(2 * n1, 1)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([w0, w1], dtype=torch.float32, device=device))
    optim = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=40)

    history = []
    best_val = -1.0
    best_path = STGCN_DIR / "stgcn_walk_run_best.pt"
    STGCN_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS / "train_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        cw = csv.DictWriter(cf, fieldnames=[
            "epoch", "train_loss", "train_acc", "val_acc", "val_precision_run",
            "val_recall_run", "val_f1_run", "seconds",
        ])
        cw.writeheader()
        epochs = 40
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
            train_acc = correct / max(total, 1)
            val = evaluate(model, val_loader, device) if val_items else {"acc": 0, "precision_run": 0, "recall_run": 0, "f1_run": 0}
            row = {
                "epoch": epoch,
                "train_loss": running / max(nbatch, 1),
                "train_acc": train_acc,
                "val_acc": val["acc"],
                "val_precision_run": val["precision_run"],
                "val_recall_run": val["recall_run"],
                "val_f1_run": val["f1_run"],
                "seconds": time.perf_counter() - t0,
            }
            history.append(row)
            cw.writerow(row)
            cf.flush()
            print(f"epoch {epoch:02d} loss={row['train_loss']:.4f} "
                  f"train_acc={train_acc:.3f} val_acc={val['acc']:.3f} "
                  f"val_f1_run={val['f1_run']:.3f} time={row['seconds']:.1f}s")
            if val["acc"] >= best_val:
                best_val = val["acc"]
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val": val,
                    "class_names": CLASS_NAMES,
                    "device_name": torch.cuda.get_device_name(idx),
                    "torch": torch.__version__,
                }, best_path)

    # Test with best checkpoint
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_loader, device) if test_items else {}
    result = {
        "ok": True,
        "device": torch.cuda.get_device_name(idx),
        "train_sequences": len(train_items),
        "val_sequences": len(val_items),
        "test_sequences": len(test_items),
        "train_walk": n0,
        "train_run": n1,
        "best_epoch": ckpt.get("epoch"),
        "best_val": ckpt.get("val"),
        "test": test,
        "weights": str(best_path),
    }
    (LOGS / "train_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    # also save last
    torch.save({"model": model.state_dict(), "class_names": CLASS_NAMES}, STGCN_DIR / "stgcn_walk_run_last.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
