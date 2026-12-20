"""Structured pruning pipeline for HoVer-Net (Magnitude-based & Class-Aware).

Implements:
1. Magnitude-based structured pruning (L1/L2-norm baseline/control).
2. Class-Aware Multi-Branch structured pruning (proposed method):
   - Per-class first-order Taylor importance on NC (tp) branch with
     inverse-frequency weighting for minority classes (granulocytes, plasma cells).
   - Segmentation preservation Taylor importance on NP + HV branches.
   - Dependency-aware group pruning on the ResNet-50 encoder via torch-pruning.

Usage (dry-run or with checkpoint):
  python scripts/pruning/prune_hovernet.py --method class_aware --pruning-ratio 0.5 --dry-run
"""

import argparse
import gc
import json
import os
import random
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch_pruning as tp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOVERNET_DIR = os.path.join(REPO_ROOT, "src", "models", "hover_net")
if HOVERNET_DIR not in sys.path:
    sys.path.insert(0, HOVERNET_DIR)

from dataloader.train_loader import FileLoader
from models.hovernet.net_desc import create_model
from models.hovernet.targets import gen_targets
from models.hovernet.utils import dice_loss, mse_loss, msge_loss, xentropy_loss


class ClassAwareMultiBranchImportance(tp.importance.Importance):
    """Precomputed per-channel Taylor importance combining class-aware NC and NP/HV."""

    def __init__(self, channel_scores: dict[nn.Module, torch.Tensor]):
        super().__init__()
        self.channel_scores = channel_scores

    @torch.no_grad()
    def __call__(self, group: tp.dependency.Group) -> torch.Tensor:
        group_imp = []
        _prune_conv_out = tp.pruner.function.prune_conv_out_channels
        for dep, idxs in group:
            layer = dep.target.module
            if layer in self.channel_scores and dep.handler == _prune_conv_out:
                scores = self.channel_scores[layer].to(layer.weight.device)
                group_imp.append(scores[idxs])
        if not group_imp:
            # Fallback to L2 magnitude if a dependency group has no scored out-channels
            for dep, idxs in group:
                layer = dep.target.module
                if isinstance(layer, nn.Conv2d) and dep.handler == _prune_conv_out:
                    w = layer.weight.data[idxs].flatten(1)
                    group_imp.append(w.norm(p=2, dim=1))
        if not group_imp:
            raise RuntimeError("Empty importance group encountered during pruning.")
        return torch.stack(group_imp, dim=0).mean(dim=0)


def set_seed(seed: int):
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_vec(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / (v.norm(p=2) + eps)


def _combine_layer_scores(
    encoder_convs: list[nn.Conv2d],
    nc_scores: dict[int, dict[nn.Conv2d, torch.Tensor]],
    seg_scores: dict[nn.Conv2d, torch.Tensor],
    norm_w: dict[int, float],
    nr_types: int,
    alpha: float,
    device: str,
) -> dict[nn.Module, torch.Tensor]:
    total_scores: dict[nn.Module, torch.Tensor] = {}
    for m in encoder_convs:
        i_nc_ca = torch.zeros(m.out_channels, device=device)
        for c in range(1, nr_types):
            i_nc_ca += norm_w[c] * _normalize_vec(nc_scores[c][m])
        i_nc_norm = _normalize_vec(i_nc_ca)
        i_seg_norm = _normalize_vec(seg_scores[m])
        total_scores[m] = alpha * i_nc_norm + (1.0 - alpha) * i_seg_norm
    return total_scores


def compute_class_aware_scores(
    model: nn.Module,
    calib_loader,
    class_counts: dict[int, int],
    nr_types: int = 6,
    gamma: float = 0.5,
    alpha: float = 0.5,
    device: str = "cuda",
    max_batches: int = 32,
    min_batches: int = 16,
    calib_tol: float = 5e-4,
) -> dict[nn.Module, torch.Tensor]:
    """Compute I_total = alpha * I_NC^CA + (1 - alpha) * I_seg for each encoder Conv2d."""
    model.eval()
    n_gpus = torch.cuda.device_count() if device == "cuda" else 0
    run_model: nn.Module = nn.DataParallel(model) if n_gpus > 1 else model
    gpu_info = f"{device} ({n_gpus} GPUs, DataParallel)" if n_gpus > 1 else device
    print(f"[Calibration] Computing class-aware Taylor scores on {gpu_info} (min={min_batches}, max={max_batches} batches)")

    encoder_convs = [
        m for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d) and not name.startswith("decoder.")
    ]

    nc_scores = {c: {m: torch.zeros(m.out_channels, device=device) for m in encoder_convs} for c in range(1, nr_types)}
    seg_scores = {m: torch.zeros(m.out_channels, device=device) for m in encoder_convs}

    # Inverse-frequency class weights w_c = 1 / N_c^gamma
    raw_w = {c: 1.0 / (max(class_counts.get(c, 1), 1) ** gamma) for c in range(1, nr_types)}
    w_sum = sum(raw_w.values())
    norm_w = {c: raw_w[c] / w_sum for c in range(1, nr_types)}

    batches_done = 0
    prev_flat: torch.Tensor | None = None
    for batch in calib_loader:
        if batches_done >= max_batches:
            break
        imgs = batch["img"].to(device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
        true_np = batch["np_map"].to(device, dtype=torch.int64)
        true_hv = batch["hv_map"].to(device, dtype=torch.float32)
        true_tp = batch["tp_map"].to(device, dtype=torch.int64).squeeze(-1)

        true_np_oh = F.one_hot(true_np, num_classes=2).float()

        # 1) Segmentation branch importance (NP + HV)
        model.zero_grad(set_to_none=True)
        pred = run_model(imgs)
        pred_np = F.softmax(pred["np"].permute(0, 2, 3, 1).contiguous(), dim=-1)
        pred_hv = pred["hv"].permute(0, 2, 3, 1).contiguous()
        loss_seg = (
            xentropy_loss(true_np_oh, pred_np)
            + dice_loss(true_np_oh, pred_np)
            + mse_loss(true_hv, pred_hv)
            + msge_loss(true_hv, pred_hv, true_np_oh[..., 1])
        )
        loss_seg.backward()
        for m in encoder_convs:
            if m.weight.grad is not None:
                seg_scores[m] += (m.weight.detach() * m.weight.grad.detach()).abs().sum(dim=(1, 2, 3))
        del pred, pred_np, pred_hv, loss_seg
        model.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # 2) Per-class NC branch importance
        for c in range(1, nr_types):
            mask_c = (true_tp == c)
            if mask_c.sum() == 0:
                continue
            model.zero_grad(set_to_none=True)
            pred = run_model(imgs)
            logits_tp = pred["tp"].permute(0, 2, 3, 1).contiguous()
            # Cross-entropy restricted to pixels of class c
            loss_c = F.cross_entropy(logits_tp[mask_c], true_tp[mask_c])
            loss_c.backward()
            for m in encoder_convs:
                if m.weight.grad is not None:
                    nc_scores[c][m] += (m.weight.detach() * m.weight.grad.detach()).abs().sum(dim=(1, 2, 3))
            del pred, logits_tp, loss_c
            model.zero_grad(set_to_none=True)
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        batches_done += 1

        # Adaptive calibration stopping once importance vector stabilizes
        if calib_tol > 0 and max_batches > min_batches:
            cur_scores = _combine_layer_scores(
                encoder_convs, nc_scores, seg_scores, norm_w, nr_types, alpha, device
            )
            cur_flat = torch.cat([cur_scores[m] for m in encoder_convs])
            if prev_flat is not None and batches_done >= min_batches:
                cos_sim = float(F.cosine_similarity(prev_flat.unsqueeze(0), cur_flat.unsqueeze(0)).item())
                if cos_sim >= 1.0 - calib_tol:
                    print(
                        f"[AdaptiveCalibration] Converged at batch {batches_done}/{max_batches} "
                        f"(cos_sim={cos_sim:.6f})."
                    )
                    del run_model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    return cur_scores
            prev_flat = cur_flat

    del run_model
    if device == "cuda":
        torch.cuda.empty_cache()
    return _combine_layer_scores(
        encoder_convs, nc_scores, seg_scores, norm_w, nr_types, alpha, device
    )


def count_model_stats(model: nn.Module, example_input: torch.Tensor) -> tuple[float, int]:
    """Return (MACs, params) using torch_pruning.utils.count_ops_and_params."""
    stats = tp.utils.count_ops_and_params(model, example_input)
    return float(stats[0]), int(stats[1])


def _make_example_inputs(device: str) -> torch.Tensor:
    """Create a properly-shaped example input for HoVer-Net 'fast' mode (256x256)."""
    return torch.randn(1, 3, 256, 256, device=device)


def prune_hovernet(
    model: nn.Module,
    method: str,
    pruning_ratio: float,
    example_input: torch.Tensor,
    calib_loader=None,
    class_counts: dict[int, int] | None = None,
    gamma: float = 0.5,
    alpha: float = 0.5,
    device: str = "cuda",
    max_batches: int = 32,
    min_batches: int = 16,
    calib_tol: float = 5e-4,
) -> nn.Module:
    """Prune HoVer-Net encoder structurally while preserving decoder branch shapes."""
    model.to(device).eval()

    # Keep all 3 decoder branches' internal/output channels intact; only encoder + skip projections adapt
    decoder_mod = model.get_submodule("decoder")
    ignored_layers: list[nn.Module] = [m for m in decoder_mod.modules() if isinstance(m, nn.Conv2d)]

    if method == "magnitude":
        imp = tp.importance.MagnitudeImportance(p=2)
    elif method == "class_aware":
        assert calib_loader is not None and class_counts is not None, (
            "class_aware pruning requires calib_loader and class_counts"
        )
        raw_nr_types = getattr(model, "nr_types", None)
        nr_types_val = raw_nr_types if isinstance(raw_nr_types, int) else 6
        scores = compute_class_aware_scores(
            model, calib_loader, class_counts,
            nr_types=nr_types_val, gamma=gamma, alpha=alpha,
            device=device, max_batches=max_batches,
            min_batches=min_batches, calib_tol=calib_tol,
        )
        imp = ClassAwareMultiBranchImportance(scores)
    else:
        raise ValueError(f"Unknown pruning method: {method}")

    # torch_pruning expects example_inputs as an iterable that maps to *args of forward()
    pruner = tp.pruner.MetaPruner(
        model,
        example_inputs=[example_input],  # type: ignore[arg-type]
        importance=imp,
        pruning_ratio=pruning_ratio,
        ignored_layers=ignored_layers,
        round_to=8,
    )
    pruner.step()
    return model


def main():
    parser = argparse.ArgumentParser(description="Prune HoVer-Net encoder")
    parser.add_argument("--method", choices=["magnitude", "class_aware"], default="class_aware")
    parser.add_argument("--pruning-ratio", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to baseline HoVer-Net .tar checkpoint")
    parser.add_argument("--save-path", type=str, default=None, help="Output path for pruned .pt model")
    parser.add_argument("--nucseg-dir", type=str, default=None, help="Override NUCSEG_DIR")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override NUCSEG_SPLITS_DIR (defaults to <nucseg-dir>/splits)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=32)
    parser.add_argument("--min-batches", type=int, default=16)
    parser.add_argument("--calib-tol", type=float, default=5e-4, help="Early calibration convergence tolerance (0 to disable)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=10, help="Random seed for reproducible calibration sampling")
    parser.add_argument("--dry-run", action="store_true", help="Test pruning on synthetic batch")
    args = parser.parse_args()

    set_seed(args.seed)

    # For dry-run, force CPU to avoid OOM on small local GPUs (real runs use Kaggle GPU)
    if args.dry_run:
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_model(input_ch=3, nr_types=6, freeze=False, mode="fast").to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("desc", ckpt)
        # Strip DataParallel 'module.' prefix if present
        cleaned_state = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in state.items()
        )
        model.load_state_dict(cleaned_state, strict=True)
        del ckpt, state, cleaned_state
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"Loaded baseline checkpoint from {args.checkpoint}")

    example_input = _make_example_inputs(device)
    macs_before, params_before = count_model_stats(model, example_input)

    # Verified leak-free NucSeg TRAIN split v2 counts (164x164 target region of splits/train.txt, 5,056 patches)
    # 1: Granulocyte, 2: Lymphocyte, 3: Plasma, 4: Stroma, 5: Tumor
    class_counts = {1: 4258, 2: 15957, 3: 4066, 4: 13036, 5: 23032}

    if args.dry_run:
        # Synthetic calibration batch matching HoVer-Net 'fast' mode (256x256 in, 164x164 out)
        # Use batch_size=1 so dry-run fits comfortably in local CPU RAM
        synth_batch = {
            "img": torch.randint(0, 255, (1, 256, 256, 3), dtype=torch.uint8),
            "np_map": torch.randint(0, 2, (1, 164, 164), dtype=torch.int64),
            "hv_map": torch.randn(1, 164, 164, 2, dtype=torch.float32),
            "tp_map": torch.randint(0, 6, (1, 164, 164), dtype=torch.int64),
        }
        calib_loader = [synth_batch]
    else:
        nucseg_dir = args.nucseg_dir or os.environ.get("NUCSEG_DIR", os.path.join(REPO_ROOT, "Dataset", "NucSeg"))
        splits_dir = args.splits_dir or os.environ.get("NUCSEG_SPLITS_DIR") or os.path.join(nucseg_dir, "splits")
        split_file = os.path.join(splits_dir, "train.txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Train split file not found: {split_file}")
        with open(split_file, "r", encoding="utf-8") as f:
            file_list = sorted(os.path.join(nucseg_dir, line.strip()) for line in f if line.strip())
        calib_ds = FileLoader(
            file_list,
            mode="valid",
            with_type=True,
            setup_augmentor=True,
            target_gen=(gen_targets, {}),
            input_shape=[256, 256],
            mask_shape=[164, 164],
        )
        calib_gen = torch.Generator()
        calib_gen.manual_seed(args.seed)
        calib_loader = DataLoader(
            calib_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=calib_gen,
            num_workers=0,
            drop_last=False,
        )

    t0 = time.time()
    pruned_model = prune_hovernet(
        model,
        method=args.method,
        pruning_ratio=args.pruning_ratio,
        example_input=example_input,
        calib_loader=calib_loader,
        class_counts=class_counts,
        gamma=args.gamma,
        alpha=args.alpha,
        device=device,
        max_batches=args.max_batches,
        min_batches=args.min_batches,
        calib_tol=args.calib_tol,
    )
    dt = time.time() - t0

    macs_after, params_after = count_model_stats(pruned_model, example_input)
    with torch.no_grad():
        out = pruned_model(example_input)

    print(f"Method: {args.method} | Target channel ratio: {args.pruning_ratio:.0%} | Time: {dt:.2f}s")
    print(f"Params: {params_before:,} -> {params_after:,} ({100*(1 - params_after/params_before):.1f}% reduction)")
    print(f"MACs  : {macs_before/1e9:.2f}G -> {macs_after/1e9:.2f}G ({100*(1 - macs_after/macs_before):.1f}% reduction)")
    print("Output shapes:", {k: tuple(v.shape) for k, v in out.items()})

    if args.save_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
        torch.save(pruned_model, args.save_path)
        meta_path = os.path.splitext(args.save_path)[0] + "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "method": args.method,
                    "pruning_ratio": args.pruning_ratio,
                    "alpha": args.alpha,
                    "gamma": args.gamma,
                    "seed": args.seed,
                    "min_batches": args.min_batches,
                    "max_batches": args.max_batches,
                    "class_counts": class_counts,
                    "params_before": params_before,
                    "params_after": params_after,
                    "macs_before": float(macs_before),
                    "macs_after": float(macs_after),
                    "pruning_time_sec": round(dt, 2),
                },
                f,
                indent=2,
            )
        print(f"Saved pruned model to {args.save_path} (metadata: {meta_path})")


if __name__ == "__main__":
    main()
