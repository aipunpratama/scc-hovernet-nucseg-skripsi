"""Evaluate baseline or pruned HoVer-Net on NucSeg test/val split.

Computes:
- Efficiency: Params, weights-only model size (MB, apple-to-apple across .tar/.pt),
  checkpoint file size (MB), MACs, FLOPs, warmed-up inference latency (ms/patch)
- Segmentation: Dice, AJI, DQ, SQ, PQ
- Classification:
  - Foreground pixel-level: overall accuracy, Macro-F1, per-class F1, 5x6 confusion matrix
  - Instance-level paired cells (IoU > 0.5): Macro-F1, per-class F1, overall accuracy
  - Multi-class instance segmentation: mPQ, per-class PQ
- Per-patient breakdown (using wsi_to_patient from patient_split.json when available)

Usage:
  python scripts/pruning/evaluate_pruned_hovernet.py \
      --model-path outputs/finetuned/ca_r0.5/best_model.pt \
      --model-type pruned \
      --split test \
      --output-json outputs/eval/ca_r0.5_test.json
"""

import argparse
import io
import json
import os
import sys
import time
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch_pruning as tp
from sklearn.metrics import classification_report, confusion_matrix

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


def get_weights_size_mb(model: torch.nn.Module) -> float:
    """Serialize weights-only state_dict to memory for an apple-to-apple size comparison."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / (1024.0 * 1024.0)


def _majority_instance_type(inst_map: np.ndarray, type_map: np.ndarray, inst_id: int) -> int:
    vals = type_map[inst_map == inst_id]
    vals = vals[vals > 0]
    if vals.size == 0:
        return 0
    return int(np.bincount(vals.astype(np.int64)).argmax())


def _summarize_f1(y_true: np.ndarray, y_pred: np.ndarray):
    labels = [1, 2, 3, 4, 5]
    if y_true.size == 0:
        return {CLASS_NAMES[c]: 0.0 for c in labels}, 0.0, 0.0, {}
    cls_report = classification_report(
        y_true.tolist(),
        y_pred.tolist(),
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
    overall_acc = float(np.mean(y_true == y_pred))
    return per_class_f1, macro_f1, overall_acc, cls_report


def load_wsi_to_patient(splits_dir: str) -> dict[str, str]:
    manifest_path = os.path.join(splits_dir, "patient_split.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("wsi_to_patient"), dict):
                return {str(k): str(v) for k, v in data["wsi_to_patient"].items()}
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def load_model(model_path: str, model_type: str, device: str):
    """Load either a baseline .tar checkpoint or a saved pruned .pt nn.Module."""
    if model_type == "pruned":
        model = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(model, torch.nn.DataParallel):
            model = model.module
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
    parser.add_argument("--warmup-iters", type=int, default=5, help="GPU warm-up iterations before latency timing")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nucseg_dir = args.nucseg_dir or os.environ.get("NUCSEG_DIR", os.path.join(REPO_ROOT, "Dataset", "NucSeg"))
    splits_dir = args.splits_dir or os.environ.get("NUCSEG_SPLITS_DIR") or os.path.join(nucseg_dir, "splits")
    split_file = os.path.join(splits_dir, f"{args.split}.txt")
    if not os.path.isfile(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    wsi_to_patient = load_wsi_to_patient(splits_dir)

    with open(split_file, "r", encoding="utf-8") as f:
        patch_paths = [os.path.join(nucseg_dir, line.strip()) for line in f if line.strip()]
    patch_paths.sort()
    if args.max_patches:
        patch_paths = patch_paths[: args.max_patches]

    model = load_model(args.model_path, args.model_type, device)
    example_in = torch.randn(1, 3, 256, 256, device=device)
    stats = tp.utils.count_ops_and_params(model, example_in)
    macs, params = float(stats[0]), int(stats[1])

    # Warm-up inference before measuring per-patch latency
    with torch.no_grad():
        for _ in range(max(0, args.warmup_iters)):
            _ = model(example_in)
        if device == "cuda":
            torch.cuda.synchronize()

    dice_list, aji_list = [], []
    dq_list, sq_list, pq_list = [], [], []
    class_pq_lists = {c: [] for c in range(1, 6)}
    y_true_pixels, y_pred_pixels = [], []
    paired_true_cls, paired_pred_cls = [], []
    latencies_ms = []

    pat_buckets = defaultdict(
        lambda: {
            "num_patches": 0,
            "dice": [],
            "aji": [],
            "pq": [],
            "class_pq": {c: [] for c in range(1, 6)},
            "y_true": [],
            "y_pred": [],
        }
    )

    print(f"Evaluating {len(patch_paths)} patches from '{args.split}' split on {device}...")
    with torch.no_grad():
        for idx, path in enumerate(patch_paths, 1):
            fname = os.path.basename(path)
            parts = fname.split("_")
            wsi = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else fname
            patient_id = wsi_to_patient.get(wsi, wsi)
            pb = pat_buckets[patient_id]
            pb["num_patches"] += 1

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

            d_val = compute_dice(gt_inst, pred_inst)
            a_val = compute_aji(gt_inst, pred_inst)
            dice_list.append(d_val)
            aji_list.append(a_val)
            pb["dice"].append(d_val)
            pb["aji"].append(a_val)

            if np.any(gt_inst > 0) and np.any(pred_inst > 0):
                gt_remap = remap_label(gt_inst)
                pr_remap = remap_label(pred_inst)
                pq_info, pair_info = get_fast_pq(gt_remap, pr_remap)
                dq_list.append(pq_info[0])
                sq_list.append(pq_info[1])
                pq_list.append(pq_info[2])
                pb["pq"].append(pq_info[2])

                # Instance-level paired cell classification (IoU > 0.5)
                paired_true_ids, paired_pred_ids = pair_info[0], pair_info[1]
                for gt_id, pr_id in zip(paired_true_ids, paired_pred_ids):
                    tc = _majority_instance_type(gt_remap, gt_type, int(gt_id))
                    pc = _majority_instance_type(pr_remap, pred_type_map, int(pr_id))
                    if 1 <= tc <= 5:
                        paired_true_cls.append(tc)
                        paired_pred_cls.append(pc)
            elif np.any(gt_inst > 0) != np.any(pred_inst > 0):
                dq_list.append(0.0)
                sq_list.append(0.0)
                pq_list.append(0.0)
                pb["pq"].append(0.0)

            for c in range(1, 6):
                gt_c = remap_label((gt_inst * (gt_type == c)).astype(np.int32))
                pr_c = remap_label((pred_inst * (pred_type_map == c)).astype(np.int32))
                if np.any(gt_c > 0) and np.any(pr_c > 0):
                    c_pq, _ = get_fast_pq(gt_c, pr_c)
                    class_pq_lists[c].append(c_pq[2])
                    pb["class_pq"][c].append(c_pq[2])
                elif np.any(gt_c > 0) or np.any(pr_c > 0):
                    class_pq_lists[c].append(0.0)
                    pb["class_pq"][c].append(0.0)

            fg_mask = gt_type > 0
            if np.any(fg_mask):
                yt = gt_type[fg_mask]
                yp = pred_type_map[fg_mask]
                y_true_pixels.append(yt)
                y_pred_pixels.append(yp)
                pb["y_true"].append(yt)
                pb["y_pred"].append(yp)

            if idx % 100 == 0 or idx == len(patch_paths):
                print(f"  Processed {idx}/{len(patch_paths)} patches...")

    y_true_all = np.concatenate(y_true_pixels) if y_true_pixels else np.array([], dtype=np.int32)
    y_pred_all = np.concatenate(y_pred_pixels) if y_pred_pixels else np.array([], dtype=np.int32)
    per_class_f1, macro_f1, overall_acc, cls_report = _summarize_f1(y_true_all, y_pred_all)

    # 5x6 foreground confusion matrix: rows = true [1..5], cols = pred [0..5] (0 = missed/background)
    cm_full = (
        confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2, 3, 4, 5])
        if y_true_all.size > 0
        else np.zeros((6, 6), dtype=np.int64)
    )
    cm_5x6 = cm_full[1:, :].tolist()

    # Instance-level paired cell classification summary (comparable in definition to HoVer-Net/Histo-Miner)
    pt_arr = np.array(paired_true_cls, dtype=np.int32)
    pp_arr = np.array(paired_pred_cls, dtype=np.int32)
    paired_per_class_f1, paired_macro_f1, paired_acc, _ = _summarize_f1(pt_arr, pp_arr)

    labels = [1, 2, 3, 4, 5]
    per_class_pq = {
        CLASS_NAMES[c]: float(np.mean(class_pq_lists[c])) if class_pq_lists[c] else 0.0
        for c in labels
    }
    mpq = float(np.mean(list(per_class_pq.values())))

    weights_size_mb = get_weights_size_mb(model)
    checkpoint_file_size_mb = os.path.getsize(args.model_path) / (1024.0 * 1024.0)

    # Per-patient summary
    per_patient = {}
    for pat_id in sorted(pat_buckets.keys()):
        pb = pat_buckets[pat_id]
        py_true = np.concatenate(pb["y_true"]) if pb["y_true"] else np.array([], dtype=np.int32)
        py_pred = np.concatenate(pb["y_pred"]) if pb["y_pred"] else np.array([], dtype=np.int32)
        p_f1, p_macro, p_acc, _ = _summarize_f1(py_true, py_pred)
        p_cls_pq = {
            CLASS_NAMES[c]: round(float(np.mean(pb["class_pq"][c])), 4) if pb["class_pq"][c] else None
            for c in labels
        }
        valid_pqs = [v for v in p_cls_pq.values() if v is not None]
        per_patient[pat_id] = {
            "num_patches": pb["num_patches"],
            "dice": round(float(np.mean(pb["dice"])), 4) if pb["dice"] else 0.0,
            "aji": round(float(np.mean(pb["aji"])), 4) if pb["aji"] else 0.0,
            "pq": round(float(np.mean(pb["pq"])), 4) if pb["pq"] else 0.0,
            "mpq": round(float(np.mean(valid_pqs)), 4) if valid_pqs else 0.0,
            "overall_accuracy": round(p_acc, 4),
            "macro_f1": round(p_macro, 4),
            "per_class_f1": p_f1,
            "per_class_pq": p_cls_pq,
            "per_class_support_pixels": {
                CLASS_NAMES[c]: int((py_true == c).sum()) for c in labels
            },
        }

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
            "model_size_mb": round(weights_size_mb, 2),
            "checkpoint_file_size_mb": round(checkpoint_file_size_mb, 2),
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
            "instance_paired": {
                "num_paired_instances": int(pt_arr.size),
                "overall_accuracy": round(paired_acc, 4),
                "macro_f1": round(paired_macro_f1, 4),
                "per_class_f1": paired_per_class_f1,
            },
            "confusion_matrix_5x6": {
                "rows_true": [CLASS_NAMES[c] for c in labels],
                "cols_pred": ["Background/Missed"] + [CLASS_NAMES[c] for c in labels],
                "matrix": cm_5x6,
            },
            "classification_report": cls_report,
        },
        "per_patient": per_patient,
    }

    print("\n=== Evaluation Summary ===")
    print(
        f"Params: {params:,} | Weights Size: {results['efficiency']['model_size_mb']:.2f} MB "
        f"(file: {results['efficiency']['checkpoint_file_size_mb']:.2f} MB) | "
        f"MACs: {results['efficiency']['macs_G']:.2f}G (FLOPs: {results['efficiency']['flops_G']:.2f}G) | "
        f"Latency: {results['efficiency']['mean_latency_ms']:.2f} ms/patch"
    )
    print(f"Seg   : Dice={results['segmentation']['dice']:.4f}, AJI={results['segmentation']['aji']:.4f}, PQ={results['segmentation']['pq']:.4f}")
    print(
        f"Class : Acc={results['classification']['overall_accuracy']:.4f}, "
        f"mPQ={results['classification']['mpq']:.4f}, Macro-F1={results['classification']['macro_f1']:.4f} "
        f"(Paired Instance Macro-F1={results['classification']['instance_paired']['macro_f1']:.4f})"
    )
    print("Per-class F1 (fg pixels):", results["classification"]["per_class_f1"])
    print("Per-class F1 (paired)   :", results["classification"]["instance_paired"]["per_class_f1"])

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
