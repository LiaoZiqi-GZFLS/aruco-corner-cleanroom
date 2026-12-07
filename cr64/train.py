"""Training loop for ``Cr64Net``: AdamW + cosine, focal + offset loss.

Model selection happens only on the ``reg_luma_bc`` valid cache: after each
epoch the model is decoded with ``decode_argmax`` and scored by the median
normalized corner L2 error, and the epoch that lowers it is written to
``best.pth``. The train cache is the only place augmentation runs, so the two
files never share a photometric path. Everything is seeded for determinism
(torch/np at 0, augmentation via ``RegLumaDataset.set_epoch``).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cr64.data import RegLumaDataset
from cr64.decode import decode_argmax
from cr64.loss import focal_loss, offset_loss
from cr64.model import Cr64Net


def corner_errors(pred, target):
    """Mean per-corner L2 distance between decoded and label corners, in [0,1]."""
    return float(np.linalg.norm(pred - target, axis=1).mean())


def evaluate_dataset(model, ds, device, batch_size=256):
    """Median corner error over the whole dataset, one forward per 256 crops.

    Batched on purpose: decoding is a per-crop numpy argmax, so evaluating one
    item at a time would pay the batch penalty for no gain. ``decode_argmax``
    never rejects, which keeps the metric defined even for an untrained model.
    """
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    errs, start = [], 0
    with torch.no_grad():
        for x, _hm, _off, _cells in loader:
            logits_hm, logits_off = model(x.to(device))
            hm = logits_hm.cpu().numpy()
            off = logits_off.cpu().numpy()
            for j in range(len(hm)):
                pred = decode_argmax(hm[j], off[j])
                errs.append(corner_errors(pred, ds.labels[start + j]))
            start += len(hm)
    return float(np.median(errs)) if errs else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", default="cache/reg64/train")
    ap.add_argument("--valid-cache", default="cache/reg64/valid")
    ap.add_argument("--input-size", type=int, default=64)
    ap.add_argument("--width", type=float, default=1.0,
                    help="channel width multiplier passed to Cr64Net")
    ap.add_argument("--norm", default="minmax", choices=["minmax", "255"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--offset-weight", type=float, default=2.0)
    ap.add_argument("--sigma-div", type=float, default=6.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/cr64_64")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Reproducibility record (spec §6/§10): the exact CLI of this run, next to
    # the weights, so the recipe of a checkpoint does not live only in shell
    # history.
    (out / "config.json").write_text(json.dumps(vars(args), indent=2),
                                     encoding="utf-8")

    train_ds = RegLumaDataset(args.train_cache, args.input_size, args.norm,
                              augment=True, limit=args.limit or None,
                              sigma_div=args.sigma_div)
    valid_ds = RegLumaDataset(args.valid_cache, args.input_size, args.norm,
                              augment=False, limit=args.limit or None,
                              sigma_div=args.sigma_div)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=True)

    model = Cr64Net(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    log_path = out / "log.jsonl"
    best = math.inf
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        total, steps = 0.0, 0
        for x, hm, off, cells in train_loader:
            x, hm, off, cells = (x.to(device), hm.to(device),
                                 off.to(device), cells.to(device))
            logits_hm, logits_off = model(x)
            loss = focal_loss(logits_hm, hm) + args.offset_weight * offset_loss(
                logits_off, off, cells)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        sched.step()
        val_err = evaluate_dataset(model, valid_ds, device)
        rec = {"epoch": epoch + 1, "train_loss": total / max(steps, 1),
               "val_corner_norm": val_err,
               "time": time.strftime("%H:%M:%S")}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out / "last.pth")
        if val_err < best:
            best = val_err
            torch.save(model.state_dict(), out / "best.pth")
    print(f"done best={best:.5f}")


if __name__ == "__main__":
    main()
