"""Evaluate baseline or pruned HoVer-Net on NucSeg test/val split.

Computes:
- Efficiency: Params, MACs, inference latency (ms/patch)
- Segmentation: Dice, AJI, DQ, SQ, PQ
- Classification: mPQ, per-class PQ, overall accuracy, Macro-F1, per-class F1
  (highlighting minority classes: Granulocyte & Plasma cell)

Usage:
  python scripts/pruning/evaluate_pruned_hovernet.py \
      --model-path outputs/finetuned/ca_r0.5/best_model.pt \
      --model-type pruned \
      --split test \
      --output-json outputs/eval/ca_r0.5_test.json
"""

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torch_pruning as tp
from sklearn.metrics import classification_report

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOVERNET_DIR = os.path.join(REPO_ROOT, "src", "models", "hover_net")
SRC_DIR = os.path.join(REPO_ROOT, "src")
for p in (HOVERNET_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics.stats_utils import get_fast_pq, remap_label
from misc.utils import cropping_center
from models.hovernet.net_desc import create_model
from models.hovernet.post_proc import process as hovernet_post_proc

CLASS_NAMES = {
    1: "Granulocyte",
    2: "Lymphocyte",
    3: "Plasma",
    4: "Stroma",
    5: "Tumor",
}


def compute_dice(true_mask: np.ndarray, pred_mask: np.ndarray) -> float:
    """Binary Dice score between non-zero instance masks."""
    t = (true_mask > 0).astype(np.float64)
    p = (pred_mask > 0).astype(np.float64)
    denom = t.sum() + p.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * (t * p).sum() / denom)


def compute_aji(true_inst: np.ndarray, pred_inst: np.ndarray) -> float:
    """Aggregated Jaccard Index (AJI) for instance segmentation."""
    true_inst = remap_label(true_inst, by_size=False)
    pred_inst = remap_label(pred_inst, by_size=False)
    true_ids = np.unique(true_inst)[1:]
    pred_ids = np.unique(pred_inst)[1:]

    if len(true_ids) == 0 and len(pred_ids) == 0:
        return 1.0
    if len(true_ids) == 0 or len(pred_ids) == 0:
        return 0.0

    overall_inter = 0.0
    overall_union = 0.0
    used_pred = set()

    for tid in true_ids:
        t_mask = true_inst == tid
        # Candidate overlapping predictions
        overlap_pids = np.unique(pred_inst[t_mask])
        overlap_pids = overlap_pids[overlap_pids > 0]

        best_iou = 0.0
        best_pid = None
        best_inter = 0.0
        best_union = float(t_mask.sum())

        for pid in overlap_pids:
            p_mask = pred_inst == pid
            inter = float(np.logical_and(t_mask, p_mask).sum())
            union = float(np.logical_or(t_mask, p_mask).sum())
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_pid = pid
                best_inter = inter
                best_union = union

        overall_inter += best_inter
        overall_union += best_union
        if best_pid is not None:
            used_pred.add(int(best_pid))

    for pid in pred_ids:
        if int(pid) not in used_pred:
            overall_union += float((pred_inst == pid).sum())

    return overall_inter / overall_union if overall_union > 0 else 0.0


def load_model(model_path: str, model_type: str, device: str):
    """Load either a baseline .tar checkpoint or a saved pruned .pt nn.Module."""
    if model_type == "pruned":
        model = torch.load(model_path, map_location=device, weights_only=False)
    elif model_type == "baseline":
        model = create_model(input_ch=3, nr_types=6, freeze=False, mode="fast")
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state = ckpt.get("desc", ckpt)
        cleaned = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in state.items()
        )
        model.load_state_dict(cleaned, strict=True)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="Evaluate HoVer-Net on NucSeg test/val split")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-type", choices=["baseline", "pruned"], required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--nucseg-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None, help="Override NUCSEG_SPLITS_DIR (defaults to <nucseg-dir>/splits)")
    parser.add_argument("--max-patches", type=int, default=None, help="Optional cap for quick debug")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nucseg_dir = args.nucseg_dir or os.environ.get("NUCSEG_DIR", os.path.join(REPO_ROOT, "Dataset", "NucSeg"))
    splits_dir = args.splits_dir or os.environ.get("NUCSEG_SPLITS_DIR") or os.path.join(nucseg_dir, "splits")
    split_file = os.path.join(splits_dir, f"{args.split}.txt")
    if not os.path.isfile(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    with open(split_file, "r", encoding="utf-8") as f:
        patch_paths = [os.path.join(nucseg_dir, line.strip()) for line in f if line.strip()]
    patch_paths.sort()
    if args.max_patches:
        patch_paths = patch_paths[: args.max_patches]

    model = load_model(args.model_path, args.model_type, device)
    example_in = torch.randn(1, 3, 256, 256, device=device)
    stats = tp.utils.count_ops_and_params(model, example_in)
    macs, params = float(stats[0]), int(stats[1])

    dice_list, aji_list = [], []
    dq_list, sq_list, pq_list = [], [], []
    class_pq_lists = {c: [] for c in range(1, 6)}
    y_true_pixels, y_pred_pixels = [], []
    latencies_ms = []

    print(f"Evaluating {len(patch_paths)} patches from '{args.split}' split on {device}...")
    with torch.no_grad():
        for idx, path in enumerate(patch_paths, 1):
            arr = np.load(path)  # (540, 540, 5): RGB(0:3), inst(3), type(4)
            img_256 = cropping_center(arr[..., :3], [256, 256])
            gt_inst = cropping_center(arr[..., 3], [164, 164]).astype(np.int32)
            gt_type = cropping_center(arr[..., 4], [164, 164]).astype(np.int32)

            inp = torch.from_numpy(img_256).to(device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(inp)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_np = F.softmax(out["np"].permute(0, 2, 3, 1), dim=-1)[0, ..., 1:2].cpu().numpy()
            pred_hv = out["hv"].permute(0, 2, 3, 1)[0].cpu().numpy()
            pred_tp_probs = F.softmax(out["tp"].permute(0, 2, 3, 1), dim=-1)[0].cpu().numpy()
            pred_tp_cls = np.argmax(pred_tp_probs, axis=-1, keepdims=True).astype(np.float32)

            pred_map = np.concatenate([pred_tp_cls, pred_np, pred_hv], axis=-1)
            pred_inst, inst_info = hovernet_post_proc(pred_map, nr_types=6)

            # Build pixel-level predicted type map from post-processed instances
            pred_type_map = np.zeros_like(pred_inst, dtype=np.int32)
            if inst_info is not None:
                for inst_id, info in inst_info.items():
                    inst_type = info.get("type")
                    if inst_type is not None:
                        pred_type_map[pred_inst == inst_id] = int(inst_type)

            dice_list.append(compute_dice(gt_inst, pred_inst))
            aji_list.append(compute_aji(gt_inst, pred_inst))

            if np.any(gt_inst > 0) and np.any(pred_inst > 0):
                pq_info, _ = get_fast_pq(remap_label(gt_inst), remap_label(pred_inst))
                dq_list.append(pq_info[0])
                sq_list.append(pq_info[1])
                pq_list.append(pq_info[2])
            elif np.any(gt_inst > 0) != np.any(pred_inst > 0):
                dq_list.append(0.0)
                sq_list.append(0.0)
                pq_list.append(0.0)

            for c in range(1, 6):
                gt_c = remap_label((gt_inst * (gt_type == c)).astype(np.int32))
                pr_c = remap_label((pred_inst * (pred_type_map == c)).astype(np.int32))
                if np.any(gt_c > 0) and np.any(pr_c > 0):
                    c_pq, _ = get_fast_pq(gt_c, pr_c)
                    class_pq_lists[c].append(c_pq[2])
                elif np.any(gt_c > 0) or np.any(pr_c > 0):
                    class_pq_lists[c].append(0.0)

            fg_mask = gt_type > 0
            if np.any(fg_mask):
                y_true_pixels.append(gt_type[fg_mask])
                y_pred_pixels.append(pred_type_map[fg_mask])

            if idx % 100 == 0 or idx == len(patch_paths):
                print(f"  Processed {idx}/{len(patch_paths)} patches...")

    y_true_all = np.concatenate(y_true_pixels) if y_true_pixels else np.array([], dtype=np.int32)
    y_pred_all = np.concatenate(y_pred_pixels) if y_pred_pixels else np.array([], dtype=np.int32)
    y_true_list: list[int] = y_true_all.tolist()
    y_pred_list: list[int] = y_pred_all.tolist()

    labels = [1, 2, 3, 4, 5]
    cls_report = classification_report(
        y_true_list,
        y_pred_list,
        labels=labels,
        target_names=[CLASS_NAMES[c] for c in labels],
        output_dict=True,
        zero_division=0,
    )
    if isinstance(cls_report, dict):
        per_class_f1 = {
            CLASS_NAMES[c]: round(float(cls_report[CLASS_NAMES[c]]["f1-score"]), 4)
            for c in labels
        }
        macro_f1 = float(cls_report["macro avg"]["f1-score"])
    else:
        per_class_f1 = {CLASS_NAMES[c]: 0.0 for c in labels}
        macro_f1 = 0.0

    per_class_pq = {
        CLASS_NAMES[c]: float(np.mean(class_pq_lists[c])) if class_pq_lists[c] else 0.0
        for c in labels
    }
    mpq = float(np.mean(list(per_class_pq.values())))
    overall_acc = float(np.mean(y_true_all == y_pred_all)) if len(y_true_all) > 0 else 0.0
    model_size_mb = os.path.getsize(args.model_path) / (1024 * 1024)

    results = {
        "model_path": args.model_path,
        "model_type": args.model_type,
        "split": args.split,
        "num_patches": len(patch_paths),
        "efficiency": {
            "params": params,
            "macs": macs,
            "macs_G": round(macs / 1e9, 3),
            "flops_G": round((2.0 * macs) / 1e9, 3),
            "model_size_mb": round(model_size_mb, 2),
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        },
        "segmentation": {
            "dice": round(float(np.mean(dice_list)), 4),
            "aji": round(float(np.mean(aji_list)), 4),
            "dq": round(float(np.mean(dq_list)) if dq_list else 0.0, 4),
            "sq": round(float(np.mean(sq_list)) if sq_list else 0.0, 4),
            "pq": round(float(np.mean(pq_list)) if pq_list else 0.0, 4),
        },
        "classification": {
            "overall_accuracy": round(overall_acc, 4),
            "mpq": round(mpq, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class_pq": {k: round(v, 4) for k, v in per_class_pq.items()},
            "per_class_f1": per_class_f1,
            "classification_report": cls_report,
        },
    }

    print("\n=== Evaluation Summary ===")
    print(
        f"Params: {params:,} | Size: {results['efficiency']['model_size_mb']:.2f} MB | "
        f"MACs: {results['efficiency']['macs_G']:.2f}G (FLOPs: {results['efficiency']['flops_G']:.2f}G) | "
        f"Latency: {results['efficiency']['mean_latency_ms']:.2f} ms/patch"
    )
    print(f"Seg   : Dice={results['segmentation']['dice']:.4f}, AJI={results['segmentation']['aji']:.4f}, PQ={results['segmentation']['pq']:.4f}")
    print(
        f"Class : Acc={results['classification']['overall_accuracy']:.4f}, "
        f"mPQ={results['classification']['mpq']:.4f}, Macro-F1={results['classification']['macro_f1']:.4f}"
    )
    print("Per-class F1:", results["classification"]["per_class_f1"])

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()