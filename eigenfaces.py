# ---------------- CONFIG ----------------
DATA_ROOT     = "./indian_clean_closedset"
OUT_DIR       = "./eigenfaces_out_indian"
RESIZE_TO     = 160           # grayscale target size (HxW)
N_COMPONENTS  = 128           # capped to <= first batch size and <= num_train-1
BATCH_SIZE    = 128           # reduce to 64 if memory is tight
GALLERY_CHUNK = 4096          # rows per chunk during cosine search
SEED          = 42
# ---------------------------------------

import io, os, gc, json, math, pickle, time
from pathlib import Path
from typing import List, Tuple, Iterable

import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import matplotlib.pyplot as plt
from sklearn.decomposition import IncrementalPCA
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

rng = np.random.default_rng(SEED)

# ---------------- utils ----------------
def _progress(stage, done, total, start_t, every=2000):
    if done % every == 0 or done == total:
        dt = max(1e-6, time.time() - start_t)
        rate = done / dt
        pct = 100.0 * done / max(1, total)
        print(f"[{stage}] {done}/{total} ({pct:5.1f}%)  {rate:7.1f} img/s", flush=True)

def list_images_by_class(root: Path) -> Tuple[List[Path], List[str], List[str]]:
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    paths, labels = [], []
    for cls in classes:
        for p in (root/cls).rglob("*"):
            if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp",".webp"):
                paths.append(p); labels.append(cls)
    return paths, labels, classes

def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    x0 = (w - s) // 2
    y0 = (h - s) // 2
    return img.crop((x0, y0, x0 + s, y0 + s))

def load_gray_resized(path: Path, out_hw=(RESIZE_TO, RESIZE_TO)) -> np.ndarray:
    with open(path, "rb") as f:
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
    # robust: center-crop to square (handles non-square inputs), then resize, then grayscale
    img = center_crop_to_square(img).resize(out_hw, Image.BILINEAR).convert("L")
    return np.asarray(img, dtype=np.uint8)  # (H,W)

def to_float_rows(imgs_u8: List[np.ndarray], d: int) -> np.ndarray:
    if not imgs_u8: return np.zeros((0, d), dtype=np.float32)
    return np.stack([im.reshape(-1) for im in imgs_u8]).astype(np.float32)

def l2_normalize_rows(X: np.ndarray, eps=1e-8) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)

def batches(paths: List[Path], labels: List[str], bsz: int) -> Iterable[Tuple[List[Path], List[str]]]:
    n = len(paths)
    idx = np.arange(n)
    for s in range(0, n, bsz):
        sl = idx[s:s+bsz]
        yield [paths[i] for i in sl], [labels[i] for i in sl]

def memmap_open(dat_path: Path) -> np.memmap:
    meta = json.loads((dat_path.parent / (dat_path.stem + ".json")).read_text())
    return np.memmap(dat_path, dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))

def save_eigenfaces_grid(components: np.ndarray, H: int, W: int, out_path: Path, k_show: int = 16):
    k = min(k_show, components.shape[0])
    comps = components[:k]
    tiles = []
    for c in comps:
        im = c.reshape(H, W)
        im = (im - im.min()) / (im.max() - im.min() + 1e-8)
        tiles.append((im * 255).astype(np.uint8))
    cols = int(math.ceil(math.sqrt(k)))
    rows = int(math.ceil(k / cols))
    grid = np.zeros((rows * H, cols * W), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r*H:(r+1)*H, c*W:(c+1)*W] = t
    plt.figure(figsize=(6,6)); plt.axis('off'); plt.imshow(grid, cmap='gray')
    plt.tight_layout(pad=0); plt.savefig(out_path, dpi=200, bbox_inches='tight'); plt.close()

# --------------- main ----------------
def main():
    np.random.seed(SEED)

    data_root = Path(DATA_ROOT)
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    tr_root = data_root / "train"
    va_root = data_root / "val"
    if not tr_root.exists() or not va_root.exists():
        raise FileNotFoundError("Expected DATA_ROOT/train and DATA_ROOT/val to exist.")

    tr_paths, tr_labels, classes = list_images_by_class(tr_root)
    va_paths, va_labels, _       = list_images_by_class(va_root)
    print(f"Train images: {len(tr_paths)} | Val images: {len(va_paths)} | Classes: {len(classes)}", flush=True)

    train_ids = set([p.parent.name for p in tr_paths])
    val_ids   = set([p.parent.name for p in va_paths])
    overlap   = sorted(train_ids & val_ids)
    print(f"Train IDs: {len(train_ids)} | Val IDs: {len(val_ids)} | Overlap: {len(overlap)}", flush=True)
    if len(overlap) == 0:
        print(">>> Warning: no identity overlap; closed-set accuracy will be ~0. "
              "Ensure you ran the cleaner to build a closed-set split.", flush=True)

    H = W = RESIZE_TO
    d = H * W

    # -------- Pass 1: global mean on TRAIN --------
    print("[stage] pass 1/3: computing global mean (train)", flush=True)
    count = 0
    mean_vec = np.zeros((d,), dtype=np.float64)
    t0 = time.time()
    for p_batch, _ in batches(tr_paths, tr_labels, BATCH_SIZE):
        imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
        X = to_float_rows(imgs, d)
        count += X.shape[0]
        mean_vec += X.sum(axis=0, dtype=np.float64)
        del imgs, X; gc.collect()
        _progress("mean", count, len(tr_paths), t0, every=2048)
    if count == 0:
        raise RuntimeError("No training images.")
    mean_vec = (mean_vec / count).astype(np.float32)
    print("[done ] mean", flush=True)

    # -------- Pass 2: IncrementalPCA fit on centered TRAIN --------
    print("[stage] pass 2/3: fitting IncrementalPCA (train)", flush=True)
    effective_nc = max(1, min(N_COMPONENTS, count - 1))
    if BATCH_SIZE < effective_nc:
        print(f"[WARN] Reducing n_components from {effective_nc} to {BATCH_SIZE} (IPCA first-batch rule).", flush=True)
        effective_nc = BATCH_SIZE
    ipca = IncrementalPCA(n_components=effective_nc, batch_size=BATCH_SIZE)

    fit_done = 0; t1 = time.time()
    for p_batch, _ in batches(tr_paths, tr_labels, BATCH_SIZE):
        imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
        X = to_float_rows(imgs, d); X -= mean_vec
        ipca.partial_fit(X)
        fit_done += X.shape[0]
        del imgs, X; gc.collect()
        _progress("ipca", fit_done, len(tr_paths), t1, every=2048)
    k = ipca.n_components_
    print(f"[done ] IPCA trained with k={k} components.", flush=True)

    # -------- Pass 3: project TRAIN (gallery) to eigenspace --------
    print("[stage] pass 3/3: projecting TRAIN to eigenspace (memmap)", flush=True)
    gallery_dat  = out_dir / "gallery_proj.dat"
    gallery_json = out_dir / "gallery_proj.json"
    labels_path  = out_dir / "labels_gallery.npy"
    N = len(tr_paths)

    mm = np.memmap(gallery_dat, dtype=np.float32, mode="w+", shape=(N, k))
    start = 0; t2 = time.time()
    for p_batch, _ in batches(tr_paths, tr_labels, BATCH_SIZE):
        imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
        X = to_float_rows(imgs, d); X -= mean_vec
        Z = ipca.transform(X).astype(np.float32)
        Z = l2_normalize_rows(Z)
        end = start + Z.shape[0]
        mm[start:end, :] = Z
        start = end
        del imgs, X, Z; gc.collect()
        _progress("proj", start, N, t2, every=2048)
    del mm
    gallery_json.write_text(json.dumps({"dtype": "float32", "shape": [N, int(k)]}, indent=2))
    np.save(labels_path, np.array(tr_labels, dtype=object))
    with open(out_dir / "model_ipca.pkl", "wb") as f:
        pickle.dump({"mean": mean_vec, "ipca": ipca, "img_shape": (H, W), "classes": classes}, f)
    save_eigenfaces_grid(ipca.components_, H, W, out_dir / "eigenfaces_grid.png", k_show=min(16, k))
    print("[done ] gallery memmap & artifacts saved", flush=True)

    # -------- Evaluate on VAL (closed-set) --------
    print("[stage] evaluating on VAL (closed-set 1-NN cosine)", flush=True)
    gallery_mm = memmap_open(gallery_dat)
    gal_labels = np.load(labels_path, allow_pickle=True)

    preds_all, gold_all = [], []
    first_batch_sims_printed = False

    for p_batch, lbl_batch in batches(va_paths, va_labels, BATCH_SIZE):
        imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
        X = to_float_rows(imgs, d); X -= mean_vec
        Q = ipca.transform(X).astype(np.float32)
        Q = l2_normalize_rows(Q)

        best_idx = np.full((Q.shape[0],), -1, dtype=np.int64)
        best_sim = np.full((Q.shape[0],), -np.inf, dtype=np.float32)

        # chunked cosine search
        for s in range(0, gallery_mm.shape[0], GALLERY_CHUNK):
            e = min(s + GALLERY_CHUNK, gallery_mm.shape[0])
            G = np.asarray(gallery_mm[s:e, :], dtype=np.float32)
            S = Q @ G.T
            idx_local = np.argmax(S, axis=1)
            sim_local = S[np.arange(S.shape[0]), idx_local]
            upd = sim_local > best_sim
            best_sim[upd] = sim_local[upd]
            best_idx[upd] = idx_local[upd] + s
            del G, S, idx_local, sim_local, upd
            gc.collect()

        if not first_batch_sims_printed and best_sim.size > 0:
            print("Example top-1 cosine sims:", best_sim[:5].tolist(), flush=True)
            first_batch_sims_printed = True

        preds_batch = gal_labels[best_idx]
        preds_all.extend(preds_batch.tolist())
        gold_all.extend(lbl_batch)
        del imgs, X, Q, best_idx, best_sim
        gc.collect()

    # -------- Metrics & confusion matrix --------
    if len(gold_all) == 0:
        print("[WARN] No validation samples; skipping metrics.", flush=True)
        acc = p = r = f1 = 0.0
        present_labels = []
        report = {}
    else:
        acc = accuracy_score(gold_all, preds_all)
        p, r, f1, _ = precision_recall_fscore_support(gold_all, preds_all, average='weighted', zero_division=0)
        present_labels = sorted(list(set(gold_all)))
        report = classification_report(gold_all, preds_all, labels=present_labels, zero_division=0, output_dict=True)

        cm = confusion_matrix(gold_all, preds_all, labels=present_labels, normalize='true')
        fig = plt.figure(figsize=(max(6, len(present_labels)*0.35), max(6, len(present_labels)*0.35)))
        plt.imshow(cm, cmap='Blues')
        plt.title('Normalized Confusion Matrix')
        plt.xlabel('Predicted'); plt.ylabel('True')
        plt.xticks(ticks=np.arange(len(present_labels)), labels=present_labels, rotation=90)
        plt.yticks(ticks=np.arange(len(present_labels)), labels=present_labels)
        plt.colorbar(); plt.tight_layout()
        plt.savefig(out_dir / "confusion_matrix.png", dpi=200); plt.close(fig)

    print(f"[VAL] Acc={acc:.4f}  Prec={p:.4f}  Rec={r:.4f}  F1={f1:.4f}", flush=True)

    # -------- Save summary --------
    meta = {
        "img_size": RESIZE_TO,
        "n_components": int(k),
        "train_images": int(len(tr_paths)),
        "val_images": int(len(va_paths)),
        "num_classes": int(len(classes)),
        "overlap_identities": overlap,
        "metrics": {
            "accuracy": float(acc), "precision_w": float(p),
            "recall_w": float(r), "f1_w": float(f1),
        },
        "artifacts": {
            "model_ipca_pkl": str(out_dir / "model_ipca.pkl"),
            "gallery_proj_dat": str(out_dir / "gallery_proj.dat"),
            "gallery_proj_json": str(out_dir / "gallery_proj.json"),
            "labels_gallery_npy": str(out_dir / "labels_gallery.npy"),
            "eigenfaces_grid_png": str(out_dir / "eigenfaces_grid.png"),
            "confusion_matrix_png": str(out_dir / "confusion_matrix.png"),
        },
    }
    (out_dir / "metrics_val.json").write_text(json.dumps(meta, indent=2))
    print("Artifacts written to:", out_dir.resolve(), flush=True)

if __name__ == "__main__":
    main()
