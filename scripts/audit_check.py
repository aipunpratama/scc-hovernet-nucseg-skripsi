"""Quick audit: cross-check key parameters across all pipeline files."""
import re, os, sys

def grep(pattern, text, default="NOT FOUND"):
    m = re.search(pattern, text)
    return m.group(1) if m else default

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src", "models", "hover_net"))

prune = open(os.path.join(REPO, "scripts/pruning/prune_hovernet.py"), encoding="utf-8").read()
fine  = open(os.path.join(REPO, "scripts/pruning/finetune_hovernet.py"), encoding="utf-8").read()
evalu = open(os.path.join(REPO, "scripts/pruning/evaluate_pruned_hovernet.py"), encoding="utf-8").read()
opt   = open(os.path.join(REPO, "src/models/hover_net/models/hovernet/opt.py"), encoding="utf-8").read()
cfg   = open(os.path.join(REPO, "src/models/hover_net/config.py"), encoding="utf-8").read()

print("=" * 55)
print("AUDIT HASIL — Pipeline HoVer-Net Class-Aware Pruning")
print("=" * 55)

# --- config.py
print("\n[config.py]")
print("  model_mode:", grep(r'model_mode = "(\w+)"', cfg))
print("  act_shape (input):", grep(r'act_shape = \[(\d+), \d+\]', cfg))
print("  out_shape (mask):", grep(r'out_shape = \[(\d+), \d+\]', cfg))
print("  train_split:", 'os.path.join(splits_dir, "train.txt")' in cfg)
print("  val_split  :", 'os.path.join(splits_dir, "val.txt")' in cfg)
print("  splits_override (NUCSEG_SPLITS_DIR):", "NUCSEG_SPLITS_DIR" in cfg)

# --- opt.py
print("\n[opt.py]")
print("  EPOCHS_P0:", grep(r'HOVERNET_EPOCHS_P0.*?"(\d+)"', opt))
print("  EPOCHS_P1:", grep(r'HOVERNET_EPOCHS_P1.*?"(\d+)"', opt))
print("  BATCH_P0 :", grep(r'HOVERNET_BATCH_SIZE_P0.*?"(\d+)"', opt))
print("  BATCH_P1 :", grep(r'HOVERNET_BATCH_SIZE_P1.*?"(\d+)"', opt))
print("  NR_PROCS :", grep(r'HOVERNET_NR_PROCS.*?"(\d+)"', opt))
print("  ConditionalSaver metric:", grep(r'ConditionalSaver\("([^"]+)"', opt))
print("  EarlyStopping patience:", grep(r'HOVERNET_PATIENCE.*?"(\d+)"', opt))
print("  EarlyStopping min_epoch_frac:", grep(r'min_epoch_frac=([\d.]+)', opt))
print("  PeriodicSaver per_n_epoch:", grep(r'PeriodicSaver\(per_n_epoch=(\d+)', opt))
print("  PeriodicSaver after ScheduleLr:", opt.find("PeriodicSaver(") > opt.find("ScheduleLr()"))

# --- prune_hovernet.py
print("\n[prune_hovernet.py]")
print("  model mode:", grep(r'mode="(\w+)"', prune))
print("  input 256:", "256, 256" in prune)
print("  mask 164 :", "164, 164" in prune)
print("  class_counts:", grep(r'class_counts = (\{[^}]+\})', prune))
print("  gamma default:", grep(r'"--gamma".*?default=([\d.]+)', prune))
print("  alpha default:", grep(r'"--alpha".*?default=([\d.]+)', prune))
print("  max_batches default:", grep(r'"--max-batches".*?default=(\d+)', prune))
print("  min_batches default:", grep(r'"--min-batches".*?default=(\d+)', prune))
print("  seed default       :", grep(r'"--seed".*?default=(\d+)', prune))

# --- finetune_hovernet.py
print("\n[finetune_hovernet.py]")
print("  epochs default:", grep(r'"--epochs".*?default=(\d+)', fine))
print("  lr default    :", grep(r'"--lr".*?default=([\de.-]+)', fine))
print("  patience default:", grep(r'"--patience".*?default=(\d+)', fine))
print("  min_delta:", grep(r'"--min-delta".*?default=([\de.-]+)', fine))
print("  scheduler default:", grep(r'"--scheduler".*?default="(\w+)"', fine))
print("  input_shape:", grep(r'input_shape=\[(\d+, \d+)\]', fine))
print("  mask_shape :", grep(r'mask_shape=\[(\d+, \d+)\]', fine))
print("  resume flag:", "--resume" in fine)

# --- evaluate_pruned_hovernet.py
print("\n[evaluate_pruned_hovernet.py]")
print("  mode fast:", 'mode="fast"' in evalu)
print("  input 256:", "[256, 256]" in evalu)
print("  crop 164 :", "164, 164" in evalu)
print("  mPQ      :", "mpq" in evalu)
print("  per_class_f1:", "per_class_f1" in evalu)
print("  model_size_mb (weights-only):", "get_weights_size_mb" in evalu)
print("  per_patient  :", "per_patient" in evalu)
print("  instance_paired:", "instance_paired" in evalu)
print("  flops_G  :", "flops_G" in evalu)

# --- splits on disk
splits_dir = os.path.join(REPO, "Dataset", "NucSeg", "splits")
for s in ("train", "val", "test"):
    p = os.path.join(splits_dir, f"{s}.txt")
    if os.path.isfile(p):
        with open(p) as f:
            n = sum(1 for l in f if l.strip())
        print(f"\n[splits/{s}.txt] {n} patches — OK")
    else:
        print(f"\n[splits/{s}.txt] MISSING!")

print("\n" + "=" * 55)
print("AUDIT SELESAI")
print("=" * 55)
