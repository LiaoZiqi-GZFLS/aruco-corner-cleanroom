"""Training loop for ``DaCoreUNet``: Adam + ReduceLROnPlateau on val weighted MSE.

Model selection is the published one: after each epoch the un-augmented valid
cache is scored by ``weighted_mse`` against the summed-Gaussian target, and the
epoch that lowers it is written to ``best.pth``. Augmentation runs only in the
train cache, so the validation metric never sees the geometry/shadow path.
Early stopping waits ``--patience`` epochs for at least ``--min-delta`` of val
improvement and then restores the best weights. Torch/numpy and the shuffle
order are seeded, and the dataset's own augmentation rng is seeded by
``(seed, epoch, index)``, so a run replays bit-exactly on the same machine.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dacore.data import DaCoreDataset
from dacore.model import DaCoreUNet
from dacore.targets import weighted_mse


def evaluate(model, loader, device):
    """Mean ``weighted_mse`` over the loader, sample-weighted across batches."""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += float(weighted_mse(y, model(x)).item()) * len(x)
            n += len(x)
    return total / max(n, 1)


def train_one_epoch(model, loader, opt, device):
    """One pass over the train loader; returns the mean batch loss."""
    model.train()
    total, steps = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = weighted_mse(y, model(x))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += float(loss.item())
        steps += 1
    return total / max(steps, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", default="cache/reg64/train")
    ap.add_argument("--valid-cache", default="cache/reg64/valid")
    ap.add_argument("--epochs", type=int, default=40,
                    help="maximum epochs; early stopping may end sooner")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8,
                    help="early-stop patience in epochs")
    ap.add_argument("--min-delta", type=float, default=1e-4,
                    help="minimum val improvement that counts as progress")
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--lr-patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/da_core")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # The recipe lives next to the weights, not in shell history.
    (out / "config.json").write_text(json.dumps(vars(args), indent=2),
                                     encoding="utf-8")

    train_ds = DaCoreDataset(args.train_cache, augment=True, seed=args.seed,
                             limit=args.limit or None)
    valid_ds = DaCoreDataset(args.valid_cache, augment=False,
                             limit=args.limit or None)
    # Seeded generator so the shuffle order (not just the augmentation) replays.
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers,
                              pin_memory=True, generator=gen)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=0)

    model = DaCoreUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=args.lr_factor, patience=args.lr_patience)

    log_path = out / "log.jsonl"
    best, best_epoch = math.inf, 0
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        train_loss = train_one_epoch(model, train_loader, opt, device)
        val_loss = evaluate(model, valid_loader, device)
        lr = float(opt.param_groups[0]["lr"])
        sched.step(val_loss)
        rec = {"epoch": epoch + 1, "train_loss": train_loss,
               "val_loss": val_loss, "lr": lr,
               "time": time.strftime("%H:%M:%S")}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out / "last.pth")
        if val_loss < best - args.min_delta:
            best, best_epoch = val_loss, epoch + 1
            torch.save(model.state_dict(), out / "best.pth")
        elif epoch + 1 - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch + 1}: best {best:.6f} "
                  f"at epoch {best_epoch}", flush=True)
            break

    # Restore the selection into the in-memory model. ``last.pth`` keeps the
    # last-epoch weights on purpose: it is the run's tail, not the selection.
    model.load_state_dict(torch.load(out / "best.pth", map_location=device))
    print(f"done best={best:.6f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
