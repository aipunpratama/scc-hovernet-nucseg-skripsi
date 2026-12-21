"""Fine-tuning script for pruned HoVer-Net models on NucSeg.

Supports Kaggle 12-hour session limits via automatic checkpointing and --resume.
Uses the exact same multi-branch HoVer-Net loss (NP: BCE+Dice, HV: MSE+MSGE, NC: BCE+Dice)
and patient-level splits (Dataset/NucSeg/splits/{train,val}.txt).

Usage:
  python scripts/pruning/finetune_hovernet.py \
      --pruned-model outputs/pruned/ca_r0.5.pt \
      --save-dir outputs/finetuned/ca_r0.5 \
      --epochs 30 --lr 1e-5 --batch-size 8 --resume
"""

import argparse
import ctypes
import gc
import json
import os
import random
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOVERNET_DIR = os.path.join(REPO_ROOT, "src", "models", "hover_net")
if HOVERNET_DIR not in sys.path:
    sys.path.insert(0, HOVERNET_DIR)

from dataloader.train_loader import FileLoader
from models.hovernet.targets import gen_targets
from models.hovernet.utils import dice_loss, mse_loss, msge_loss, xentropy_loss


def set_seed(seed: int):
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _release_host_memory():
    """Release unused Python/glibc host memory and CUDA cache to prevent Kaggle SIGKILL (OOM)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _worker_init_fn(worker_id: int):
    """Initialize per-worker imgaug RNG seeds when num_workers > 0."""
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    worker_seed = int(torch.randint(0, 2**32, (1,))[0].cpu().item()) + worker_id
    if isinstance(worker_info.dataset, FileLoader):
        worker_info.dataset.setup_augmentor(worker_id, worker_seed)


def build_dataloaders(nucseg_dir: str, splits_dir: str, batch_size: int, num_workers: int, seed: int = 10):
    """Build train and validation DataLoaders from patient-level split files."""
    loaders = {}
    for split_name, loader_mode in [("train", "train"), ("val", "valid")]:
        split_file = os.path.join(splits_dir, f"{split_name}.txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file, "r", encoding="utf-8") as f:
            file_list = [os.path.join(nucseg_dir, line.strip()) for line in f if line.strip()]
        file_list.sort()
        ds = FileLoader(
            file_list,
            mode=loader_mode,
            with_type=True,
            setup_augmentor=(num_workers == 0),
            target_gen=(gen_targets, {}),
            input_shape=[256, 256],
            mask_shape=[164, 164],
        )
        gen = torch.Generator()
        gen.manual_seed(seed)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            generator=gen if split_name == "train" else None,
            drop_last=(split_name == "train"),
            num_workers=num_workers,
            worker_init_fn=_worker_init_fn if num_workers > 0 else None,
            pin_memory=False,
            **({"prefetch_factor": 1} if num_workers > 0 else {}),
        )
    return loaders["train"], loaders["val"]


def compute_hovernet_loss(model, batch_data, device: str, nr_types: int = 6):
    """Compute HoVer-Net multi-branch loss matching opt.py (all weights = 1.0)."""
    imgs = batch_data["img"].to(device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
    true_np = batch_data["np_map"].to(device, dtype=torch.int64)
    true_hv = batch_data["hv_map"].to(device, dtype=torch.float32)
    true_tp = batch_data["tp_map"].to(device, dtype=torch.int64)
    if true_tp.ndim == 4:
        true_tp = true_tp.squeeze(-1)

    true_np_oh = F.one_hot(true_np, num_classes=2).float()
    true_tp_oh = F.one_hot(true_tp, num_classes=nr_types).float()

    pred_dict = model(imgs)
    pred_dict = OrderedDict(
        (k, v.permute(0, 2, 3, 1).contiguous()) for k, v in pred_dict.items()
    )
    pred_np = F.softmax(pred_dict["np"], dim=-1)
    pred_hv = pred_dict["hv"]
    pred_tp = F.softmax(pred_dict["tp"], dim=-1)

    loss_np_bce = xentropy_loss(true_np_oh, pred_np)
    loss_np_dice = dice_loss(true_np_oh, pred_np)
    loss_hv_mse = mse_loss(true_hv, pred_hv)
    loss_hv_msge = msge_loss(true_hv, pred_hv, true_np_oh[..., 1])
    loss_tp_bce = xentropy_loss(true_tp_oh, pred_tp)
    loss_tp_dice = dice_loss(true_tp_oh, pred_tp)

    total_loss = (
        loss_np_bce + loss_np_dice
        + loss_hv_mse + loss_hv_msge
        + loss_tp_bce + loss_tp_dice
    )
    metrics = {
        "total": total_loss.item(),
        "np_bce": loss_np_bce.item(),
        "np_dice": loss_np_dice.item(),
        "hv_mse": loss_hv_mse.item(),
        "hv_msge": loss_hv_msge.item(),
        "tp_bce": loss_tp_bce.item(),
        "tp_dice": loss_tp_dice.item(),
    }
    return total_loss, metrics


def run_epoch(model, loader, optimizer, device: str, train: bool, nr_types: int = 6):
    """Run one training or validation epoch."""
    model.train() if train else model.eval()
    totals = {}
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch_data in loader:
            if train:
                optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_hovernet_loss(model, batch_data, device, nr_types)
            if train:
                loss.backward()
                optimizer.step()
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v
            n_batches += 1
            del batch_data, loss, metrics

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune pruned HoVer-Net on NucSeg")
    parser.add_argument("--pruned-model", type=str, required=True, help="Path to pruned .pt model")
    parser.add_argument("--save-dir", type=str, required=True, help="Directory to save checkpoints/logs")
    parser.add_argument("--nucseg-dir", type=str, default=None, help="Override NUCSEG_DIR")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override NUCSEG_SPLITS_DIR (defaults to <nucseg-dir>/splits)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--scheduler", choices=["plateau", "step"], default="plateau")
    parser.add_argument("--step-size", type=int, default=15, help="StepLR decay step (if --scheduler step)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (0 to disable)")
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=10,
        help="Minimum epoch before best-model selection and early stopping begin",
    )
    parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimum val_loss improvement")
    parser.add_argument("--seed", type=int, default=10, help="Random seed for reproducible fine-tuning")
    parser.add_argument("--resume", action="store_true", help="Resume from last_ckpt.pt in save-dir")
    args = parser.parse_args()

    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)
    nucseg_dir = args.nucseg_dir or os.environ.get("NUCSEG_DIR", os.path.join(REPO_ROOT, "Dataset", "NucSeg"))
    splits_dir = args.splits_dir or os.environ.get("NUCSEG_SPLITS_DIR") or os.path.join(nucseg_dir, "splits")

    raw_model = torch.load(args.pruned_model, map_location="cpu", weights_only=False)
    if isinstance(raw_model, torch.nn.DataParallel):
        raw_model = raw_model.module
    if hasattr(raw_model, "freeze"):
        raw_model.freeze = False
    nr_types = getattr(raw_model, "nr_types", 6) or 6
    raw_model.to(device)

    optimizer = optim.Adam(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    if args.scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-7
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.5)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    stopped_early = False
    history = []

    last_ckpt_path = os.path.join(args.save_dir, "last_ckpt.pt")
    best_model_path = os.path.join(args.save_dir, "best_model.pt")
    history_path = os.path.join(args.save_dir, "history.json")

    if args.resume and os.path.isfile(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["model_state"]
        if any(k.startswith("module.") for k in state.keys()):
            state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        raw_model.load_state_dict(state)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        best_epoch = ckpt.get("best_epoch", 0)
        patience_counter = ckpt.get("patience_counter", 0)
        stopped_early = bool(ckpt.get("stopped_early", False))
        if os.path.isfile(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        print(f"Resumed from epoch {ckpt['epoch']} (best_val_loss={best_val_loss:.4f} @ ep {best_epoch})")
        del ckpt, state
        _release_host_memory()
        if stopped_early and os.path.isfile(best_model_path):
            print(f"[Resume] Fine-tuning already stopped early at epoch {start_epoch - 1}. Skipping.")
            return

    n_gpus = torch.cuda.device_count() if device == "cuda" else 0
    model = torch.nn.DataParallel(raw_model) if n_gpus > 1 else raw_model
    gpu_info = f"{device} ({n_gpus} GPUs, DataParallel)" if n_gpus > 1 else device

    effective_min_epochs = min(max(1, args.min_epochs), args.epochs)

    train_loader, val_loader = build_dataloaders(nucseg_dir, splits_dir, args.batch_size, args.num_workers, seed=args.seed)
    print(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | "
        f"Device: {gpu_info} | min_epochs: {effective_min_epochs}"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, optimizer, device, train=True, nr_types=nr_types)
        val_metrics = run_epoch(model, val_loader, optimizer, device, train=False, nr_types=nr_types)
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics["total"])
        else:
            scheduler.step()
        dt = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "time_sec": round(dt, 1),
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(row)

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_metrics['total']:.4f} | val_loss={val_metrics['total']:.4f} "
            f"(np_dice_loss={val_metrics['np_dice']:.4f}, tp_dice_loss={val_metrics['tp_dice']:.4f}) "
            f"| lr={row['lr']:.2e} | {dt:.1f}s"
        )

        if epoch >= effective_min_epochs:
            if val_metrics["total"] < best_val_loss - args.min_delta:
                best_val_loss = val_metrics["total"]
                best_epoch = epoch
                patience_counter = 0
                torch.save(raw_model, best_model_path)
                print(f"  -> New best model saved to {best_model_path} (val_loss={best_val_loss:.4f})")
            else:
                patience_counter += 1

            if args.patience > 0 and patience_counter >= args.patience:
                stopped_early = True
        else:
            print(
                f"  [Warmup] Epoch {epoch}/{effective_min_epochs - 1}: "
                f"best-model selection & EarlyStopping start at epoch {effective_min_epochs}"
            )

        # Save resumable checkpoint every epoch (unwrapped state_dict for single/multi-GPU portability)
        torch.save(
            {
                "epoch": epoch,
                "model_state": raw_model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
                "stopped_early": stopped_early,
            },
            last_ckpt_path,
        )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        _release_host_memory()

        if stopped_early:
            print(
                f"[EarlyStopping] No val_loss improvement >= {args.min_delta} for "
                f"{args.patience} epochs. Stopping at epoch {epoch} (best @ ep {best_epoch})."
            )
            break

    total_time_sec = round(sum(float(r["time_sec"]) for r in history), 1)
    summary = {
        "epochs_completed": len(history),
        "min_epochs": effective_min_epochs,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "stopped_early": stopped_early,
        "total_training_time_sec": total_time_sec,
    }
    with open(os.path.join(args.save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Fine-tuning complete: {len(history)} epochs in {total_time_sec:.1f}s (best val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
