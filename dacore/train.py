"""Training loop for ``DaCoreUNet``: Adam + ReduceLROnPlateau on val weighted MSE.

Model selection is the published one: after each epoch the valid cache is scored
by ``weighted_mse`` against the summed-Gaussian target, and the epoch that
lowers it is written to ``best.pth``. By default the valid cache is clean, so
the selection metric never sees the geometry/shadow path. Early stopping waits
``--patience`` epochs for at least ``--min-delta`` of val improvement and then
restores the best weights. Torch/numpy and the shuffle order are seeded, and the
dataset's own augmentation rng is seeded by ``(seed, epoch, draw)``, so a run
replays bit-exactly on the same machine.

``--reference-iteration`` switches both datasets to the published draw schedule
(``dacore.data.ReferenceDrawDataset``): a permutation drawn once, only the first
``ceil(N/batch)`` crops sampled each epoch, no reshuffle, and an *augmented*
valid set with ``seed + 1`` - that is what the reference generator does, so the
selection metric is the noisier one the paper's trainer watched.

Long runs are session-bounded: ``state.pt`` is rewritten after every epoch with
the model, optimizer, scheduler, selection (``best``/``best_epoch``), the
DataLoader generator state and, when AMP is on, the gradient scaler, and
``--resume`` continues from the epoch after the saved one. ``--amp`` adds CUDA
autocast + ``GradScaler`` around the same hyperparameters; it is refused on CPU,
where fp32 is already the only path this loop uses.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dacore.data import DaCoreDataset, ReferenceDrawDataset
from dacore.model import DaCoreUNet
from dacore.targets import weighted_mse


def evaluate(model, loader, device, amp=False):
    """Mean ``weighted_mse`` over the loader, sample-weighted across batches.

    The forward runs under autocast when ``amp`` is on, but the loss itself is
    always fp32: a squared-error sum is exactly the reduction fp16 cannot carry,
    and this number drives both model selection and the LR scheduler.
    """
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(x)
            total += float(weighted_mse(y, out.float()).item()) * len(x)
            n += len(x)
    return total / max(n, 1)


def train_one_epoch(model, loader, opt, device, scaler=None):
    """One pass over the train loader; returns the mean batch loss.

    ``scaler`` is the AMP ``GradScaler`` (``None`` = fp32). The unscaled loss is
    what gets reported, so a run reads the same regardless of AMP.
    """
    model.train()
    total, steps = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            out = model(x)
        loss = weighted_mse(y, out.float())
        opt.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        total += float(loss.item())
        steps += 1
    return total / max(steps, 1)


def should_early_stop(epoch, best_epoch, patience):
    """True once ``epoch`` completed epochs brought no gain since ``best_epoch``.

    The ``best_epoch > 0`` guard is what makes ``--patience 1000`` a no-op for a
    1000-epoch run: an unset selection epoch must not count as patience spent,
    and with ``best_epoch >= 1`` the first possible stop is epoch
    ``best_epoch + patience >= 1001``.
    """
    return best_epoch > 0 and epoch - best_epoch >= patience


def iteration_mode(reference_iteration):
    """Name of the data schedule, recorded in ``config.json`` and every log line."""
    return "reference" if reference_iteration else "epoch-shuffle"


def build_datasets(args):
    """``(train_ds, valid_ds)`` for the selected draw schedule.

    The default path is one item per crop, shuffled every epoch, with a clean
    valid cache. ``--reference-iteration`` instead uses the published schedule:
    a permutation drawn once, ``ceil(N/batch)`` unique crops per epoch sampled
    ``batch`` times each, no reshuffle, and a valid set that is augmented off the
    same fixed schedule with ``seed + 1`` (the reference passes ``augment=True``
    to both generators). ``--limit`` is handed to the datasets so it trims the
    pool *before* ``ceil(N/batch)`` is computed.
    """
    limit = args.limit or None
    if args.reference_iteration:
        train_ds = ReferenceDrawDataset(args.train_cache, args.batch_size,
                                        augment=True, seed=args.seed,
                                        limit=limit)
        valid_ds = ReferenceDrawDataset(args.valid_cache, args.batch_size,
                                        augment=True, seed=args.seed + 1,
                                        limit=limit)
        return train_ds, valid_ds
    return (DaCoreDataset(args.train_cache, augment=True, seed=args.seed,
                          limit=limit),
            DaCoreDataset(args.valid_cache, augment=False, limit=limit))


def build_loaders(train_ds, valid_ds, args):
    """``(train_loader, valid_loader, generator)``; the generator seeds the shuffle.

    Reference iteration turns the shuffle off: the dataset already carries the
    draw order, and re-shuffling would break the fixed permutation.
    """
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=not args.reference_iteration,
                              drop_last=False, num_workers=args.workers,
                              pin_memory=True, generator=gen)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size,
                              shuffle=False, drop_last=False, num_workers=0)
    return train_loader, valid_loader, gen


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
    ap.add_argument("--reference-iteration", action="store_true",
                    help="published draw schedule: ceil(N/batch) unique crops "
                         "per epoch, no reshuffle, augmented valid")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/state.pt if it exists")
    ap.add_argument("--amp", action="store_true",
                    help="CUDA autocast + GradScaler (ignored on CPU)")
    ap.add_argument("--out", default="runs/da_core")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # AMP is a CUDA path only: on CPU autocast would mean bf16, which is a
    # different recipe, so a stray --amp there trains in fp32 and says so.
    amp = bool(args.amp) and device.type == "cuda"
    if args.amp and not amp:
        print("--amp needs CUDA; training in fp32", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mode = iteration_mode(args.reference_iteration)
    # The recipe lives next to the weights, not in shell history.
    (out / "config.json").write_text(
        json.dumps({**vars(args), "amp_effective": amp, "iteration": mode},
                   indent=2),
        encoding="utf-8")

    train_ds, valid_ds = build_datasets(args)
    train_loader, valid_loader, gen = build_loaders(train_ds, valid_ds, args)
    print(f"iteration={mode} train={len(train_ds)} valid={len(valid_ds)} "
          f"batches={len(train_loader)}", flush=True)

    model = DaCoreUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=args.lr_factor, patience=args.lr_patience)
    scaler = torch.amp.GradScaler(device.type, enabled=True) if amp else None

    # Resume point: everything the next session needs to continue the same run,
    # including the shuffle stream, so a split run matches an uninterrupted one
    # up to float32 reduction order.
    state_path = out / "state.pt"
    start_epoch, best, best_epoch = 0, math.inf, 0
    if args.resume and state_path.exists():
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        best = float(state["best"])
        best_epoch = int(state["best_epoch"])
        gen.set_state(state["generator"].cpu())
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        if bool(state.get("amp", False)) != amp:
            print(f"resume: state was amp={bool(state.get('amp', False))}, "
                  f"this session runs amp={amp}", flush=True)
        print(f"resumed from {state_path} at epoch {start_epoch} "
              f"(best {best:.6f} at epoch {best_epoch}, amp={amp})",
              flush=True)
    elif args.resume:
        print(f"--resume: {state_path} not found, starting at epoch 1",
              flush=True)

    log_path = out / "log.jsonl"
    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        # Both schedules key their augmentation on the epoch; the reference one
        # also augments valid, so it has to advance in step with train.
        valid_ds.set_epoch(epoch)
        train_loss = train_one_epoch(model, train_loader, opt, device, scaler)
        val_loss = evaluate(model, valid_loader, device, amp)
        lr = float(opt.param_groups[0]["lr"])
        sched.step(val_loss)
        rec = {"epoch": epoch + 1, "train_loss": train_loss,
               "val_loss": val_loss, "lr": lr, "amp": amp,
               "iteration": mode, "resumed_from": start_epoch,
               "time": time.strftime("%H:%M:%S")}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out / "last.pth")
        improved = val_loss < best - args.min_delta
        if improved:
            best, best_epoch = val_loss, epoch + 1
            torch.save(model.state_dict(), out / "best.pth")
        torch.save({"model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "epoch": epoch + 1, "best": best,
                    "best_epoch": best_epoch, "generator": gen.get_state(),
                    "amp": amp,
                    "scaler": scaler.state_dict() if scaler else None},
                   state_path)
        if not improved and should_early_stop(epoch + 1, best_epoch,
                                              args.patience):
            print(f"early stop at epoch {epoch + 1}: best {best:.6f} "
                  f"at epoch {best_epoch}", flush=True)
            break

    # Restore the selection into the in-memory model. ``last.pth`` keeps the
    # last-epoch weights on purpose: it is the run's tail, not the selection.
    model.load_state_dict(torch.load(out / "best.pth", map_location=device))
    print(f"done best={best:.6f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
