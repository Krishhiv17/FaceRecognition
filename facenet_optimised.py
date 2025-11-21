"""
deep_faces_baseline_optimized.py
Closed-set face recognition baseline with ArcFace or FaceNet embeddings.
- Quiet + bounded SVM/LogReg tuning (no convergence spam).
- Safe lazy imports (no crash if a backbone lib is missing).
- Robust caching, confusion matrix & reports.
"""

# ---------------- CONFIG ----------------
DATA_ROOT        = "./indian_clean_closedset"
OUT_DIR          = "./deep_out_indian_opt"

PREFERRED_BACKBONE = "arcface_r100"     # "arcface_r100" or "facenet_vggface2"

USE_FLIP_TTA     = True
RANDOM_SEED      = 42

ARCFACE_SIZE     = 112
FACENET_SIZE     = 160

BATCH_MAX_CPU    = 64
BATCH_MAX_MPS    = 128
BATCH_MAX_CUDA   = 192

SVM_C            = 5.0
SVM_BALANCED     = True

# Optional ID filtering (off to match your best run)
ENABLE_ID_FILTER = False
MIN_TRAIN_PER_ID = 5
MIN_VAL_PER_ID   = 1
MAX_TRAIN_PER_ID = None
# ----------------------------------------

import os, io, gc, json, time, pickle, hashlib, random, collections, itertools, warnings
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=FutureWarning)

np.random.seed(RANDOM_SEED); random.seed(RANDOM_SEED)

# ----------------- data helpers -----------------
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def list_imgs(root: Path) -> Tuple[List[Path], List[str], List[str]]:
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    paths, labels = [], []
    for c in classes:
        for p in (root/c).rglob("*"):
            if p.suffix.lower() in VALID_EXT:
                paths.append(p); labels.append(c)
    return paths, labels, classes

def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    x0 = (w - s)//2; y0 = (h - s)//2
    return img.crop((x0, y0, x0+s, y0+s))

def load_rgb(path: Path) -> Image.Image:
    with open(path, "rb") as f:
        return Image.open(io.BytesIO(f.read())).convert("RGB")

def pil_hflip(im: Image.Image) -> Image.Image:
    return im.transpose(Image.FLIP_LEFT_RIGHT)

# ----------------- backbones -----------------
class ArcFaceEmbedder:
    """
    InsightFace ArcFace (r100) via onnxruntime.
    """
    def __init__(self):
        try:
            from insightface import model_zoo
            self.model = model_zoo.get_model('arcface_r100_v1')
            self.model.prepare(ctx_id=-1)  # CPU/CoreML EP
        except Exception as e:
            raise ImportError(f"insightface not available: {e}")
        self.size = ARCFACE_SIZE
        # (Optional) print providers
        try:
            sess = getattr(self.model, 'session', None)
            if sess is not None and hasattr(sess, 'get_providers'):
                provs = sess.get_providers()
                print(f"[arcface] onnxruntime providers: {provs}")
        except Exception:
            pass

    def preprocess_arr(self, img: Image.Image) -> np.ndarray:
        im = center_crop_to_square(img).resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        arr = (arr - 127.5) / 127.5   # [-1,1], HWC
        return arr

    def __call__(self, batch_imgs: List[Image.Image]) -> np.ndarray:
        X = np.stack([self.preprocess_arr(im) for im in batch_imgs], axis=0)  # N H W C
        X = np.transpose(X, (0, 3, 1, 2)).astype(np.float32)                  # N C H W
        with self.model._ctx_holder():
            embs = self.model.forward(X).astype(np.float32)  # (N,512)
        embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        return embs

class FaceNetEmbedder:
    """
    FaceNet InceptionResnetV1 (facenet-pytorch, pretrained='vggface2').
    Uses MPS on Apple Silicon if available, else CUDA, else CPU.
    """
    def __init__(self):
        import torch
        from torchvision import transforms
        from facenet_pytorch import InceptionResnetV1

        self.torch = torch
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        torch.set_num_threads(min(4, os.cpu_count() or 4))

        self.model = InceptionResnetV1(pretrained='vggface2', classify=False).eval().to(self.device)
        self.size = FACENET_SIZE
        self.tx = transforms.Compose([
            transforms.Resize((self.size, self.size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
        ])

    def _tensor_batch(self, imgs: List[Image.Image]):
        return self.torch.stack([self.tx(center_crop_to_square(im)) for im in imgs], dim=0).to(self.device)

    def __call__(self, batch_imgs: List[Image.Image]) -> np.ndarray:
        torch = self.torch
        xb = self._tensor_batch(batch_imgs)
        with torch.no_grad():
            z = self.model(xb).cpu().numpy().astype(np.float32)
        z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        del xb
        return z

def select_batch_size(name: str) -> int:
    try:
        import torch
        if name.startswith("arcface"):
            return BATCH_MAX_CPU
        if torch.backends.mps.is_available():
            return BATCH_MAX_MPS
        elif torch.cuda.is_available():
            return BATCH_MAX_CUDA
        else:
            return BATCH_MAX_CPU
    except Exception:
        return BATCH_MAX_CPU

def build_embedder(preferred: str):
    if preferred == "arcface_r100":
        try:
            emb = ArcFaceEmbedder()
            name = "arcface_r100"
            return name, emb, select_batch_size(name)
        except Exception as e:
            print(f"[warn] ArcFace unavailable: {e}\n        Falling back to FaceNet.")
            emb = FaceNetEmbedder()
            name = "facenet_vggface2"
            return name, emb, select_batch_size(name)
    else:
        try:
            emb = FaceNetEmbedder()
            name = "facenet_vggface2"
            return name, emb, select_batch_size(name)
        except Exception as e:
            print(f"[warn] FaceNet unavailable: {e}\n        Trying ArcFace.")
            emb = ArcFaceEmbedder()
            name = "arcface_r100"
            return name, emb, select_batch_size(name)

# ----------------- optional filtering -----------------
def filter_identities(paths_tr, labels_tr, paths_va, labels_va,
                      min_tr=5, min_va=1, max_tr=None):
    ct_tr = collections.Counter(labels_tr)
    ct_va = collections.Counter(labels_va)
    keep = {c for c in set(labels_tr) if ct_tr[c] >= min_tr and ct_va.get(c,0) >= min_va}
    tr_pairs = [(p,y) for p,y in zip(paths_tr, labels_tr) if y in keep]
    if max_tr is not None:
        by = collections.defaultdict(list)
        for p,y in tr_pairs:
            by[y].append((p,y))
        tr_pairs = [pair for y,items in by.items()
                    for pair in (random.sample(items, max_tr) if len(items) > max_tr else items)]
    va_pairs = [(p,y) for p,y in zip(paths_va, labels_va) if y in keep]
    tr_paths = [p for p,_ in tr_pairs]; tr_labels=[y for _,y in tr_pairs]
    va_paths = [p for p,_ in va_pairs]; va_labels=[y for _,y in va_pairs]
    classes = sorted(list(keep))
    return tr_paths, tr_labels, va_paths, va_labels, classes

# ----------------- embedding runners -----------------
def cache_tag(name: str, flip: bool, ntr: int, nva: int, ncls: int) -> str:
    s = f"{name}|flip={int(flip)}|ntr={ntr}|nva={nva}|ncls={ncls}"
    return hashlib.md5(s.encode()).hexdigest()[:10]

def embeddings_valid(path: Path, dim=512) -> bool:
    if not path.exists(): return False
    try:
        arr = np.load(path, mmap_mode="r")
        return arr.ndim == 2 and arr.shape[1] == dim and arr.shape[0] > 0
    except Exception:
        return False

def embed_paths(paths: List[Path], embedder, batch: int, flip: bool, resize_first: int) -> np.ndarray:
    N = len(paths)
    embs = None
    t0 = time.time()
    for s in range(0, N, batch):
        chunk = paths[s:s+batch]
        imgs = [center_crop_to_square(load_rgb(p)).resize((resize_first, resize_first), Image.BILINEAR) for p in chunk]

        Z = embedder(imgs)
        if flip:
            fl = [pil_hflip(im) for im in imgs]
            Zf = embedder(fl)
            Z = 0.5 * (Z + Zf)
            Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)

        embs = Z if embs is None else np.vstack([embs, Z])

        del imgs, Z
        if flip: del fl
        gc.collect()

        done = min(N, s+batch)
        if done % (batch*10) == 0 or done == N:
            dt = max(1e-6, time.time() - t0)
            print(f"[embed] {done}/{N} ({100.0*done/N:5.1f}%)  {done/dt:6.1f} img/s", flush=True)
    return embs.astype(np.float32)

# ----------------- quiet, bounded tuners -----------------
def eval_preds(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    print(f"[{name:10}] Acc={acc:.4f}  Prec={p:.4f}  Rec={r:.4f}  F1={f1:.4f}", flush=True)
    return {"acc":float(acc),"prec":float(p),"rec":float(r),"f1":float(f1)}

def tune_linear_svc_quiet(Ztr, y_tr, Zva, y_va,
                          Cs=(0.5, 1.0, 2.0, 5.0),
                          class_weights=(None, 'balanced'),
                          losses=('hinge', 'squared_hinge'),
                          multi_opts=('ovr', 'crammer_singer'),
                          max_iter=15000, tol=5e-4,
                          time_budget_sec=180, early_stop_no_improve=12):
    start = time.time()
    dual_flag = False if Ztr.shape[0] > Ztr.shape[1] else True

    best = {"acc": -1.0, "model": None, "cfg": None, "pred": None}
    tried = 0
    no_improve = 0

    print("[SVM*      ] grid tuning LinearSVC (quiet)...", flush=True)
    for C, cw, loss, multi in itertools.product(Cs, class_weights, losses, multi_opts):
        if time.time() - start > time_budget_sec:
            print(f"[SVM*      ] time budget (~{time_budget_sec}s) reached; stopping early.", flush=True)
            break
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            try:
                clf = LinearSVC(
                    C=C, class_weight=cw, loss=loss, multi_class=multi,
                    dual=dual_flag, random_state=42, max_iter=max_iter, tol=tol
                )
                clf.fit(Ztr, y_tr)
                pred = clf.predict(Zva)
                acc = accuracy_score(y_va, pred)
                tried += 1
                improved = acc > best["acc"] + 1e-6
                if improved:
                    best.update(acc=acc, model=clf, cfg=(C, cw, loss, multi, dual_flag), pred=pred)
                    no_improve = 0
                else:
                    no_improve += 1
                print(f"[SVM* try  ] C={C:<4} cw={str(cw):9} loss={loss:13} multi={multi:14} dual={dual_flag}  Acc={acc:.4f}", flush=True)
                if no_improve >= early_stop_no_improve:
                    print(f"[SVM*      ] early-stop: {early_stop_no_improve} non-improving configs in a row.", flush=True)
                    break
            except Exception as e:
                tried += 1
                print(f"[SVM* skip ] C={C} cw={cw} loss={loss} multi={multi} -> {type(e).__name__}", flush=True)
                continue

    if best["pred"] is None:
        raise RuntimeError("No LinearSVC config succeeded.")
    C, cw, loss, multi, dual_used = best["cfg"]
    print(f"[SVM* best ] C={C} cw={cw} loss={loss} multi={multi} dual={dual_used}", flush=True)
    metr_svm = eval_preds("SVM* best", y_va, best["pred"])
    metr_svm.update({"C":C,"class_weight":cw,"loss":loss,"multi":multi,"dual":dual_used,"tried":tried})
    return best["model"], best["pred"], metr_svm

def tune_logreg_quiet(Ztr, y_tr, Zva, y_va, Cs=(0.5,1.0,2.0,5.0,10.0)):
    print("[LOGR*     ] tuning LogisticRegression (quiet)...", flush=True)
    best = {"acc": -1.0, "model": None, "C": None, "pred": None}
    for C in Cs:
        try:
            lr = LogisticRegression(C=C, max_iter=2500, class_weight='balanced', solver="lbfgs")
            lr.fit(Ztr, y_tr)
            pred = lr.predict(Zva)
            acc = accuracy_score(y_va, pred)
            if acc > best["acc"]:
                best = {"acc":acc, "model":lr, "C":C, "pred":pred}
            print(f"[LOGR* try ] C={C:<4} Acc={acc:.4f}", flush=True)
        except Exception as e:
            print(f"[LOGR* skip] C={C} -> {type(e).__name__}", flush=True)
            continue
    print(f"[LOGR* best] C={best['C']}", flush=True)
    metr_lr = eval_preds("LOGR* best", y_va, best["pred"])
    metr_lr.update({"C":best["C"]})
    return best["model"], best["pred"], metr_lr

# ----------------- main -----------------
def main():
    np.random.seed(RANDOM_SEED)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")

    data_root = Path(DATA_ROOT)
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    tr_root = data_root / "train"
    va_root = data_root / "val"
    if not tr_root.exists() or not va_root.exists():
        raise FileNotFoundError("Expected DATA_ROOT/train and DATA_ROOT/val to exist.")

    tr_paths, tr_labels, classes = list_imgs(tr_root)
    va_paths, va_labels, _       = list_imgs(va_root)

    if ENABLE_ID_FILTER:
        tr_paths, tr_labels, va_paths, va_labels, classes = filter_identities(
            tr_paths, tr_labels, va_paths, va_labels,
            min_tr=MIN_TRAIN_PER_ID, min_va=MIN_VAL_PER_ID, max_tr=MAX_TRAIN_PER_ID
        )

    print(f"Train {len(tr_paths)} | Val {len(va_paths)} | Classes {len(classes)}")

    cls_to_int = {c:i for i,c in enumerate(classes)}
    y_tr = np.array([cls_to_int[y] for y in tr_labels], dtype=np.int64)
    y_va = np.array([cls_to_int.get(y, -1) for y in va_labels], dtype=np.int64)

    name, embedder, batch_size = build_embedder(PREFERRED_BACKBONE)
    resize_to = ARCFACE_SIZE if name.startswith("arcface") else FACENET_SIZE
    print(f"[backbone] Using: {name}  |  batch={batch_size}  |  resize={resize_to}  |  flip_TTA={USE_FLIP_TTA}")

    tag = cache_tag(name, USE_FLIP_TTA, len(tr_paths), len(va_paths), len(classes))
    emb_tr_path = out_dir / f"emb_{name}_{tag}_train.npy"
    emb_va_path = out_dir / f"emb_{name}_{tag}_val.npy"
    meta_path   = out_dir / f"emb_{name}_{tag}_meta.json"

    if embeddings_valid(emb_tr_path) and embeddings_valid(emb_va_path):
        print("[cache] loading cached embeddings ...")
        Ztr = np.load(emb_tr_path); Zva = np.load(emb_va_path)
    else:
        print("[embed] computing train embeddings ...")
        Ztr = embed_paths(tr_paths, embedder, batch=batch_size, flip=USE_FLIP_TTA, resize_first=resize_to)
        print("[embed] computing val embeddings ...")
        Zva = embed_paths(va_paths, embedder, batch=batch_size, flip=USE_FLIP_TTA, resize_first=resize_to)
        np.save(emb_tr_path, Ztr); np.save(emb_va_path, Zva)
        meta = {
            "backbone": name, "flip_tta": bool(USE_FLIP_TTA),
            "train_images": len(tr_paths), "val_images": len(va_paths),
            "classes": classes, "batch_size": batch_size, "resize": resize_to
        }
        meta_path.write_text(json.dumps(meta, indent=2))

    if Ztr.shape[0] == 0 or Zva.shape[0] == 0:
        raise RuntimeError("Loaded empty embeddings; delete cached .npy files and rerun.")

    # --- Baseline SVM & 1-NN (as before) ---
    print("[clf] training Linear SVM ...")
    class_weight = 'balanced' if SVM_BALANCED else None
    svm = LinearSVC(C=SVM_C, class_weight=class_weight, random_state=RANDOM_SEED, max_iter=8000, tol=1e-3)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        svm.fit(Ztr, y_tr)
    pred_svm = svm.predict(Zva)
    metr_svm = eval_preds("SVM", y_va, pred_svm)

    print("[clf] evaluating 1-NN (cosine) ...")
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine").fit(Ztr, y_tr)
    pred_knn = knn.predict(Zva)
    metr_1nn = eval_preds("1-NN", y_va, pred_knn)

    # --- Quiet, bounded tuning (optional boost) ---
    svm_star, pred_svm_star, metr_svm_star = tune_linear_svc_quiet(Ztr, y_tr, Zva, y_va)
    lr_star,  pred_lr_star,  metr_lr_star  = tune_logreg_quiet(Ztr, y_tr, Zva, y_va)

    # Simple ensemble vote among SVM*, LOGR*, 1-NN
    from collections import Counter
    votes = np.vstack([pred_svm_star, pred_lr_star, pred_knn])
    ens_pred = np.array([Counter(votes[:, j]).most_common(1)[0][0] for j in range(votes.shape[1])])
    metr_ens = eval_preds("ENSEMBLE", y_va, ens_pred)

    # Pick best for CM
    candidates = [("SVM", pred_svm, metr_svm["acc"]),
                  ("1NN", pred_knn, metr_1nn["acc"]),
                  ("SVM*", pred_svm_star, metr_svm_star["acc"]),
                  ("LOGR*", pred_lr_star, metr_lr_star["acc"]),
                  ("ENS", ens_pred, metr_ens["acc"])]
    best_name, cm_pred, _ = max(candidates, key=lambda t: t[2])

    # ----------------- Confusion Matrix -----------------
    present_labels = sorted(list(set(y_va.tolist())))
    fig = plt.figure(figsize=(max(6, len(present_labels)*0.35), max(6, len(present_labels)*0.35)))
    cm = confusion_matrix(y_va, cm_pred, labels=present_labels, normalize='true')
    plt.imshow(cm, cmap='Blues')
    plt.title(f'Normalized Confusion Matrix ({name}+{best_name})')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.xticks(ticks=np.arange(len(present_labels)), labels=[classes[i] for i in present_labels], rotation=90)
    plt.yticks(ticks=np.arange(len(present_labels)), labels=[classes[i] for i in present_labels])
    plt.colorbar(); plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{name}_{tag}.png", dpi=180)
    plt.close(fig)

    # ----------------- Report & save -----------------
    # IMPORTANT: only report on labels present in y_va to avoid length mismatch
    rep_labels = present_labels
    rep_names  = [classes[i] for i in present_labels]
    rep_svm    = classification_report(y_va, pred_svm, labels=rep_labels, target_names=rep_names,
                                       zero_division=0, output_dict=True)
    rep_1nn    = classification_report(y_va, pred_knn, labels=rep_labels, target_names=rep_names,
                                       zero_division=0, output_dict=True)

    summary = {
        "backbone": name,
        "flip_tta": bool(USE_FLIP_TTA),
        "train_images": len(tr_paths),
        "val_images": len(va_paths),
        "num_classes": len(classes),
        "batch_size": batch_size,
        "results": {
            "svm": metr_svm,
            "1nn": metr_1nn,
            "svm_star": metr_svm_star,
            "logreg_star": metr_lr_star,
            "ensemble": metr_ens
        },
        "artifacts": {
            "emb_train_npy": str(emb_tr_path),
            "emb_val_npy": str(emb_va_path),
            "svm_pickle": str(out_dir / f"svm_{name}_{tag}.pkl"),
            "knn_pickle": str(out_dir / f"knn_{name}_{tag}.pkl"),
            "confusion_matrix_png": str(out_dir / f"confusion_matrix_{name}_{tag}.png"),
            "metrics_json": str(out_dir / f"metrics_{name}_{tag}.json"),
        }
    }

    with open(out_dir / f"svm_{name}_{tag}.pkl", "wb") as f:
        pickle.dump({"svm": svm, "classes": classes, "cls_to_int": {c:i for i,c in enumerate(classes)}}, f)
    with open(out_dir / f"knn_{name}_{tag}.pkl", "wb") as f:
        pickle.dump({"knn": knn, "classes": classes, "cls_to_int": {c:i for i,c in enumerate(classes)}}, f)

    (out_dir / f"report_svm_{name}_{tag}.json").write_text(json.dumps(rep_svm, indent=2))
    (out_dir / f"report_1nn_{name}_{tag}.json").write_text(json.dumps(rep_1nn, indent=2))
    (out_dir / f"metrics_{name}_{tag}.json").write_text(json.dumps(summary, indent=2))

    print("Artifacts written to:", out_dir.resolve())

if __name__ == "__main__":
    main()
