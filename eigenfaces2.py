# ---------------- CONFIG ----------------
DATA_ROOT      = "./indian_clean_closedset"
OUT_DIR        = "./eigenfaces2_out_indian"
RESIZE_TO      = 160            # grayscale target size (HxW)
N_COMPONENTS   = 128            # will be capped to <= first batch size and <= num_train-1
BATCH_SIZE     = 128            # set 64 if memory is tight
GALLERY_CHUNK  = 4096           # rows per chunk during cosine search & class pooling
SEED           = 42

# Preprocessing
GAMMA          = 0.8            # try {None, 0.7, 0.8, 0.9}; None disables gamma
USE_EQUALIZE   = True           # histogram equalization (toggle to A/B)

# PCA / classifier options
USE_WHITENING       = False     # start False (safer on messy data)
WHITEN_VAR_FLOOR_FR = 1e-3      # variance floor as fraction of median var (if whitening True)

# Evaluators (run any combination)
EVAL_1NN        = True          # classic 1-NN cosine over the full gallery
EVAL_CENTROIDS  = False         # cosine vs per-ID mean (can hurt on multi-modal classes)
EVAL_CLASS_MAX  = True          # cosine per class via max over gallery members
TOPM_CLASS_AVG  = 3             # set None for pure max; or small int (e.g., 3 or 5) to avg top-M

# Optional robustness (off by default to keep it fast)
USE_FLIP_AVG_G  = False         # flip-avg gallery projections
USE_FLIP_AVG_Q  = False         # flip-avg query projections
# ---------------------------------------

import io, os, gc, json, math, pickle, time
from pathlib import Path
from typing import List, Tuple, Iterable
from collections import defaultdict

import numpy as np
from PIL import Image, ImageFile, ImageOps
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
    img = center_crop_to_square(img).resize(out_hw, Image.BILINEAR).convert("L")
    if USE_EQUALIZE:
        img = ImageOps.equalize(img)
    arr = np.asarray(img, dtype=np.uint8)
    if GAMMA is not None and abs(GAMMA - 1.0) > 1e-6:
        a = arr.astype(np.float32) / 255.0
        a = np.clip(a, 1e-6, 1.0) ** GAMMA
        arr = np.rint(a * 255.0).astype(np.uint8)
    return arr

def flip_h(arr_u8: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr_u8[:, ::-1])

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
        print(">>> Warning: no identity overlap; closed-set accuracy will be ~0.", flush=True)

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

    # -------- Whitening vector with CLAMP (optional) --------
    if USE_WHITENING:
        ev = ipca.explained_variance_.astype(np.float32)  # (k,)
        med = np.median(ev)
        floor = max(WHITEN_VAR_FLOOR_FR * med, 1e-8)      # e.g., 0.001 * median variance
        ev_clamped = np.maximum(ev, floor)
        whiten_vec = 1.0 / np.sqrt(ev_clamped)
        print(f"[whiten] median_var={med:.6g} floor={floor:.6g}", flush=True)
    else:
        whiten_vec = None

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
        if USE_FLIP_AVG_G:
            Zs = []
            for im in imgs:
                x  = im.reshape(1, -1).astype(np.float32) - mean_vec
                z  = ipca.transform(x).astype(np.float32)
                if USE_WHITENING: z *= whiten_vec
                imf = flip_h(im)
                xf = imf.reshape(1, -1).astype(np.float32) - mean_vec
                zf = ipca.transform(xf).astype(np.float32)
                if USE_WHITENING: zf *= whiten_vec
                zmean = l2_normalize_rows((z + zf) * 0.5)
                Zs.append(zmean[0])
            Z = np.stack(Zs).astype(np.float32)
        else:
            X = to_float_rows(imgs, d); X -= mean_vec
            Z = ipca.transform(X).astype(np.float32)
            if USE_WHITENING: Z *= whiten_vec
            Z = l2_normalize_rows(Z)

        end = start + len(imgs)
        mm[start:end, :] = Z
        start = end
        del imgs, Z
        if not USE_FLIP_AVG_G:
            del X
        gc.collect()
        _progress("proj", start, N, t2, every=2048)
    del mm
    gallery_json.write_text(json.dumps({"dtype": "float32", "shape": [N, int(k)]}, indent=2))
    np.save(labels_path, np.array(tr_labels, dtype=object))
    with open(out_dir / "model_ipca.pkl", "wb") as f:
        pickle.dump({
            "mean": mean_vec, "ipca": ipca, "img_shape": (H, W),
            "classes": classes, "whiten_vec": whiten_vec
        }, f)
    save_eigenfaces_grid(ipca.components_, H, W, out_dir / "eigenfaces_grid.png", k_show=min(16, k))
    print("[done ] gallery memmap & artifacts saved", flush=True)

    # -------- Open gallery + labels --------
    gallery_mm = memmap_open(gallery_dat)
    gal_labels = np.load(labels_path, allow_pickle=True)

    # -------- Optionally build centroids --------
    centroids = None
    centroid_labels = None
    if EVAL_CENTROIDS:
        print("[stage] computing class centroids", flush=True)
        labels_unique = sorted(list(set(gal_labels.tolist())))
        label_to_idx = {lab: i for i, lab in enumerate(labels_unique)}
        sum_mat = np.zeros((len(labels_unique), k), dtype=np.float32)
        cnt = np.zeros((len(labels_unique),), dtype=np.int32)

        for s in range(0, gallery_mm.shape[0], GALLERY_CHUNK):
            e = min(s + GALLERY_CHUNK, gallery_mm.shape[0])
            G = np.asarray(gallery_mm[s:e, :], dtype=np.float32)
            labs = gal_labels[s:e]
            for i, lab in enumerate(labs):
                li = label_to_idx[lab]
                sum_mat[li] += G[i]
                cnt[li] += 1
            del G, labs
            gc.collect()

        centroids = sum_mat / np.maximum(1, cnt)[:, None]
        centroids = l2_normalize_rows(centroids)
        centroid_labels = np.array(labels_unique, dtype=object)
        print("[done ] centroids ready", flush=True)

    # -------- Build per-class index lists (for class-max/top-M) --------
    class_ix_arrays = None
    class_names = None
    if EVAL_CLASS_MAX:
        class_indices = defaultdict(list)
        for i, lab in enumerate(gal_labels.tolist()):
            class_indices[lab].append(i)
        class_names = np.array(sorted(class_indices.keys()), dtype=object)
        # Sort indices for stable chunking
        class_ix_arrays = [np.array(sorted(class_indices[n]), dtype=np.int64) for n in class_names]
        print(f"[stage] class-max evaluator: {len(class_names)} classes", flush=True)

    # -------- Helpers to project queries --------
    def project_queries(p_batch_imgs: List[np.ndarray]) -> np.ndarray:
        if USE_FLIP_AVG_Q:
            Qs = []
            for im in p_batch_imgs:
                x  = im.reshape(1, -1).astype(np.float32) - mean_vec
                q  = ipca.transform(x).astype(np.float32)
                if USE_WHITENING: q *= whiten_vec
                imf = flip_h(im)
                xf = imf.reshape(1, -1).astype(np.float32) - mean_vec
                qf = ipca.transform(xf).astype(np.float32)
                if USE_WHITENING: qf *= whiten_vec
                qmean = l2_normalize_rows((q + qf) * 0.5)
                Qs.append(qmean[0])
            return np.stack(Qs).astype(np.float32)
        else:
            X = to_float_rows(p_batch_imgs, d); X -= mean_vec
            Q = ipca.transform(X).astype(np.float32)
            if USE_WHITENING: Q *= whiten_vec
            return l2_normalize_rows(Q)

    # -------- Evaluators --------
    def eval_1nn():
        preds, gold = [], []
        first_print = False
        for p_batch, lbl_batch in batches(va_paths, va_labels, BATCH_SIZE):
            imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
            Q = project_queries(imgs)
            best_idx = np.full((Q.shape[0],), -1, dtype=np.int64)
            best_sim = np.full((Q.shape[0],), -np.inf, dtype=np.float32)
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
            preds.extend(gal_labels[best_idx].tolist())
            gold.extend(lbl_batch)
            if not first_print and best_sim.size > 0:
                print("Example 1-NN top-1 sims:", best_sim[:5].tolist(), flush=True)
                first_print = True
            del imgs, Q, best_idx, best_sim; gc.collect()
        return gold, preds

    def eval_centroids():
        preds, gold = [], []
        first_print = False
        for p_batch, lbl_batch in batches(va_paths, va_labels, BATCH_SIZE):
            imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
            Q = project_queries(imgs)
            S = Q @ centroids.T
            best = np.argmax(S, axis=1)
            preds.extend(centroid_labels[best].tolist())
            gold.extend(lbl_batch)
            if not first_print and S.size > 0:
                print("Example centroid top-1 sims:", S.max(axis=1)[:5].tolist(), flush=True)
                first_print = True
            del imgs, Q, S; gc.collect()
        return gold, preds

    def eval_class_max():
        preds, gold = [], []
        first_print = False
        for p_batch, lbl_batch in batches(va_paths, va_labels, BATCH_SIZE):
            imgs = [load_gray_resized(p, (H, W)) for p in p_batch]
            Q = project_queries(imgs)  # (q,k)

            qn = Q.shape[0]
            C  = len(class_ix_arrays)
            class_scores = np.full((qn, C), -np.inf, dtype=np.float32)

            # loop classes; for each class, get max or top-M avg similarity over its members (in chunks)
            for ci, idxs in enumerate(class_ix_arrays):
                for s in range(0, len(idxs), GALLERY_CHUNK):
                    sub = idxs[s:s+GALLERY_CHUNK]
                    G = np.asarray(gallery_mm[sub, :], dtype=np.float32)   # (g,k)
                    S = Q @ G.T                                           # (q,g)
                    if TOPM_CLASS_AVG is None:
                        local = S.max(axis=1)                              # (q,)
                    else:
                        m = min(TOPM_CLASS_AVG, S.shape[1]) if S.shape[1] > 0 else 1
                        part = np.partition(S, -m, axis=1)[:, -m:]
                        local = part.mean(axis=1)
                    class_scores[:, ci] = np.maximum(class_scores[:, ci], local)
                    del G, S
                gc.collect()

            best = np.argmax(class_scores, axis=1)
            preds.extend(class_names[best].tolist())
            gold.extend(lbl_batch)
            if not first_print and class_scores.size > 0:
                print("Example class-max top-1 sims:", class_scores.max(axis=1)[:5].tolist(), flush=True)
                first_print = True
            del imgs, Q, class_scores; gc.collect()
        return gold, preds

    # -------- Run evaluations --------
    results = {}
    if EVAL_1NN:
        print("[stage] evaluating 1-NN cosine ...", flush=True)
        y_true, y_pred = eval_1nn()
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
        results["1NN"] = {"acc": acc, "prec": p, "rec": r, "f1": f1}
        print(f"[1-NN ] Acc={acc:.4f} Prec={p:.4f} Rec={r:.4f} F1={f1:.4f}", flush=True)

    if EVAL_CENTROIDS and (centroids is not None):
        print("[stage] evaluating centroids cosine ...", flush=True)
        y_true, y_pred = eval_centroids()
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
        results["CENT"] = {"acc": acc, "prec": p, "rec": r, "f1": f1}
        print(f"[CENT ] Acc={acc:.4f} Prec={p:.4f} Rec={r:.4f} F1={f1:.4f}", flush=True)

    if EVAL_CLASS_MAX:
        print("[stage] evaluating class-max cosine ...", flush=True)
        y_true, y_pred = eval_class_max()
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
        results["CLSMAX"] = {"acc": acc, "prec": p, "rec": r, "f1": f1}
        print(f"[CLSMAX] Acc={acc:.4f} Prec={p:.4f} Rec={r:.4f} F1={f1:.4f}", flush=True)

    # pick best for confusion matrix / summary
    if results:
        best_key = max(results, key=lambda k: results[k]["acc"])
        best_stats = results[best_key]
        print(f"[BEST ] {best_key} chosen for confusion matrix.", flush=True)
        # recompute preds for best key to build CM
        if best_key == "1NN":
            y_true, y_pred = eval_1nn()
        elif best_key == "CENT":
            y_true, y_pred = eval_centroids()
        else:
            y_true, y_pred = eval_class_max()
    else:
        print("[WARN] No evaluation selected.", flush=True)
        y_true, y_pred = [], []

    # -------- Confusion matrix for best model --------
    if len(y_true) == 0:
        print("[WARN] No validation samples; skipping metrics/CM.", flush=True)
    else:
        present_labels = sorted(list(set(y_true)))
        cm = confusion_matrix(y_true, y_pred, labels=present_labels, normalize='true')
        fig = plt.figure(figsize=(max(6, len(present_labels)*0.35), max(6, len(present_labels)*0.35)))
        plt.imshow(cm, cmap='Blues')
        plt.title('Normalized Confusion Matrix')
        plt.xlabel('Predicted'); plt.ylabel('True')
        plt.xticks(ticks=np.arange(len(present_labels)), labels=present_labels, rotation=90)
        plt.yticks(ticks=np.arange(len(present_labels)), labels=present_labels)
        plt.colorbar(); plt.tight_layout()
        plt.savefig(out_dir / "confusion_matrix.png", dpi=200); plt.close(fig)

    # -------- Save summary --------
    meta = {
        "img_size": RESIZE_TO,
        "n_components": int(k),
        "train_images": int(len(tr_paths)),
        "val_images": int(len(va_paths)),
        "num_classes": int(len(classes)),
        "overlap_identities": overlap,
        "use_equalize": bool(USE_EQUALIZE),
        "gamma": GAMMA,
        "use_whitening": bool(USE_WHITENING),
        "whiten_var_floor_frac_of_median": WHITEN_VAR_FLOOR_FR,
        "evaluators": {
            "EVAL_1NN": bool(EVAL_1NN),
            "EVAL_CENTROIDS": bool(EVAL_CENTROIDS),
            "EVAL_CLASS_MAX": bool(EVAL_CLASS_MAX),
            "TOPM_CLASS_AVG": None if TOPM_CLASS_AVG is None else int(TOPM_CLASS_AVG),
        },
        "use_flip_avg_gallery": bool(USE_FLIP_AVG_G),
        "use_flip_avg_query": bool(USE_FLIP_AVG_Q),
        "results": results,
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
