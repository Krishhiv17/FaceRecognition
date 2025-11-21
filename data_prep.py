# ------------- CONFIG -------------
SRC_ROOT    = "./Indian_Face_Dataset"   # contains train/ and val/
OUT_ROOT    = "./indian_clean_closedset"
MIN_PER_ID  = 5                         # drop identities with <5 images
VAL_RATIO   = 0.2
USE_SYMLINK = True                      # will fallback to copy if symlink fails
SEED        = 42
# -----------------------------------

import re, os, random, shutil
from pathlib import Path
random.seed(SEED)

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _split_camel(s: str) -> str:
    return re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', s)

def normalize_identity(raw: str) -> str:
    s = _split_camel(raw)
    s = s.replace("-", " ").replace("_", " ")
    s = re.sub(r"[^A-Za-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s.replace(" ", "_")  # final: snake_case

def collect_all_images(src_root: Path):
    pooled = {}  # ident -> [paths]
    for split in ("train", "val"):
        sdir = src_root / split
        if not sdir.exists(): 
            continue
        for cls in sorted([d for d in sdir.iterdir() if d.is_dir()]):
            ident = normalize_identity(cls.name)
            for p in cls.rglob("*"):
                if p.is_file() and p.suffix.lower() in VALID_EXT:
                    pooled.setdefault(ident, []).append(p)
    return pooled

def ensure_clean_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def link_or_copy(src: Path, dst: Path):
    if USE_SYMLINK:
        try:
            if dst.exists(): dst.unlink()
            os.symlink(src.resolve(), dst)
            return
        except (OSError, NotImplementedError):
            pass
    shutil.copy2(src, dst)

def main():
    src = Path(SRC_ROOT)
    if not (src / "train").exists() or not (src / "val").exists():
        raise FileNotFoundError("Expected SRC_ROOT/train and SRC_ROOT/val to exist.")

    # 1) Pool images and normalize names
    buckets = collect_all_images(src)
    print(f"[scan] identities (raw normalized): {len(buckets)}")

    # 2) Drop tiny identities
    buckets = {i: sorted(fs) for i, fs in buckets.items() if len(fs) >= MIN_PER_ID}
    print(f"[keep] identities (>= {MIN_PER_ID} imgs): {len(buckets)}")

    if not buckets:
        raise RuntimeError("No identities with enough images after filtering.")

    # 3) Make fresh closed-set split
    out_tr = Path(OUT_ROOT) / "train"
    out_vl = Path(OUT_ROOT) / "val"
    ensure_clean_dir(out_tr)
    ensure_clean_dir(out_vl)

    n_tr = n_vl = 0
    for ident, files in buckets.items():
        random.shuffle(files)
        n = len(files)
        n_val = max(1, round(n * VAL_RATIO))
        n_train = max(1, n - n_val)
        if n_train == 0: n_train, n_val = n - 1, 1

        train_files = files[:n_train]
        val_files   = files[n_train:n_train+n_val]

        for split, group in (("train", train_files), ("val", val_files)):
            out_dir = (out_tr if split == "train" else out_vl) / ident
            out_dir.mkdir(parents=True, exist_ok=True)
            for src_path in group:
                link_or_copy(src_path, out_dir / src_path.name)

        n_tr += len(train_files); n_vl += len(val_files)

    print(f"[done] train images: {n_tr} | val images: {n_vl}")
    print("Closed-set split at:", Path(OUT_ROOT).resolve())

if __name__ == "__main__":
    main()
