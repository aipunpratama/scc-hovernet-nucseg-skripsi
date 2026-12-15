"""Create a leak-free patient-level Train/Val/Test split for NucSeg.

Reads Dataset/NucSeg_PatientID.csv and all .npy patches under Dataset/NucSeg/{Train,Val},
verifies zero patient/WSI overlap across splits, and writes portable split manifests
(JSON + TXT) that work both locally and on Kaggle.
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

# Stratified patient-level split v2 (12 Train / 3 Val / 3 Test; 74.2% / 14.8% / 11.0% patches)
# Jointly balanced across 40x/20x resolutions (Train holds 50.0% of 20x patches via pat_16)
# AND all 5 cell classes (Train 63.6%-78.3%, Val 8.1%-20.0%, Test 13.3%-19.9%),
# with all 3 substantial Test patients (>=112 patches) containing all 5 cell classes.
VAL_PATIENTS = ["pat_2", "pat_6", "pat_17"]
TEST_PATIENTS = ["pat_3", "pat_10", "pat_13"]


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    nucseg_dir = os.path.join(repo_root, "Dataset", "NucSeg")
    csv_path = os.path.join(repo_root, "Dataset", "NucSeg_PatientID.csv")

    df = pd.read_csv(csv_path, sep=";")
    wsi_to_pat = dict(zip(df["image.name"], df["patientID"]))
    wsi_to_res = dict(zip(df["image.name"], df["resolution"]))

    all_patches = sorted(
        glob.glob(os.path.join(nucseg_dir, "Train", "540x540_164x164", "*.npy"))
        + glob.glob(os.path.join(nucseg_dir, "Val", "540x540_164x164", "*.npy"))
    )
    assert len(all_patches) > 0, f"No .npy patches found under {nucseg_dir}"

    splits = {"train": [], "val": [], "test": []}
    split_patients = {"train": set(), "val": set(), "test": set()}
    split_wsis = {"train": set(), "val": set(), "test": set()}

    for abs_path in all_patches:
        fname = os.path.basename(abs_path)
        parts = fname.split("_")
        wsi = f"{parts[0]}_{parts[1]}"
        pat = wsi_to_pat[wsi]
        rel_path = os.path.relpath(abs_path, nucseg_dir).replace("\\", "/")

        if pat in VAL_PATIENTS:
            key = "val"
        elif pat in TEST_PATIENTS:
            key = "test"
        else:
            key = "train"

        splits[key].append(rel_path)
        split_patients[key].add(pat)
        split_wsis[key].add(wsi)

    # Verify zero overlap
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (split_patients[a] & split_patients[b]), f"Patient overlap: {a} vs {b}"
        assert not (split_wsis[a] & split_wsis[b]), f"WSI overlap: {a} vs {b}"

    out_dir = os.path.join(nucseg_dir, "splits")
    os.makedirs(out_dir, exist_ok=True)

    for key, paths in splits.items():
        with open(os.path.join(out_dir, f"{key}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(paths) + "\n")

    manifest = {
        "total_patches": len(all_patches),
        "wsi_to_patient": {
            wsi: wsi_to_pat[wsi]
            for wsi in sorted(wsi_to_pat.keys(), key=lambda x: int(x.split("_")[1]))
        },
        "splits": {
            key: {
                "num_patches": len(splits[key]),
                "num_patients": len(split_patients[key]),
                "patients": sorted(split_patients[key], key=lambda x: int(x.split("_")[1])),
                "wsis": sorted(split_wsis[key], key=lambda x: int(x.split("_")[1])),
            }
            for key in ["train", "val", "test"]
        },
    }
    with open(os.path.join(out_dir, "patient_split.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Patient-level split created successfully:")
    for key in ["train", "val", "test"]:
        info = manifest["splits"][key]
        pct = 100.0 * info["num_patches"] / len(all_patches)
        print(
            f"  {key.upper():5s}: {info['num_patches']:4d} patches ({pct:5.1f}%), "
            f"{info['num_patients']:2d} patients, {len(info['wsis']):2d} WSIs -> {info['patients']}"
        )


if __name__ == "__main__":
    main()
