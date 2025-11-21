# arcface_strong.py
# High-accuracy closed-set face recognition using ArcFace embeddings + multiple classifiers.
# Targets >80% accuracy by defaulting to ArcFace r100, flip TTA, class filtering, and strong linear heads.
#
# Expected layout:
#   DATA_ROOT/
#     train/<identity>/*.jpg|png|...
#     val/<identity>/*.jpg|png|...
#
# Outputs:
#   OUT_DIR/
#     emb_train.npy / emb_val.npy   - cached L2-normalized embeddings
#     labels_train.npy / labels_val.npy
#     metrics.json                  - accuracy/prec/rec/F1 per classifier
#     confusion_matrix.png

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ===================
# ====  CONFIG  =====
# ===================
DATA_ROOT = "./indian_clean_closedset"
OUT_DIR = "./arcface_out_indian"

# Filtering: keep only IDs with enough samples; cap very large IDs to reduce class imbalance noise.
MIN_TRAIN_PER_ID = 8
MIN_VAL_PER_ID = 1
MAX_TRAIN_PER_ID = 120  # set None to disable capping

USE_FLIP_TTA = True
RANDOM_SEED = 42

ARCFACE_SIZE = 112
BATCH_EMB = 96  # tuned for M1; drop to 64 if you hit OOM

# Linear classifiers
SVM_C = 8.0
SVM_BALANCED = True
LOGREG_C = 12.0  # multinomial

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ================
# ==== UTILS =====
# ================
def list_imgs(root: Path) -> Tuple[List[Path], List[str]]:
    paths, labels = [], []
    for cls in sorted([d for d in root.iterdir() if d.is_dir()]):
        for p in cls.rglob("*"):
            if p.suffix.lower() in VALID_EXT:
                paths.append(p)
                labels.append(cls.name)
    return paths, labels


def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    x0 = (w - s) // 2
    y0 = (h - s) // 2
    return img.crop((x0, y0, x0 + s, y0 + s))


def load_rgb(path: Path) -> Image.Image:
    with open(path, "rb") as f:
        return Image.open(f).convert("RGB")


def l2norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


# =======================
# ==== ARC FACE I/O ====
# =======================
class ArcFaceEmbedder:
    """
    ArcFace r100 via insightface + onnxruntime. Uses CPU/CoreML providers by default.
    """

    def __init__(self, size=ARCFACE_SIZE):
        from insightface import model_zoo

        self.size = size
        self.model = model_zoo.get_model("arcface_r100_v1")

        if self.model is not None:
            # Try CoreML/CPU; if that fails, surface a clear error
            try:
                self.model.prepare(ctx_id=-1)
            except Exception:
                self.model.prepare(ctx_id=0)
        else:
            # Fallback: fetch recognition model from FaceAnalysis pack (buffalo_l)
            try:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
                app.prepare(ctx_id=0, det_size=(640, 640))
                recog = app.models.get("recognition")
                if recog is None:
                    raise RuntimeError("FaceAnalysis returned no recognition model.")
                self.model = recog
            except Exception as e:
                raise RuntimeError(
                    "ArcFace weights not available. Ensure insightface model cache is present "
                    "(~/.insightface) or internet access to download arcface_r100_v1/buffalo_l."
                ) from e

    def _pre(self, img: Image.Image) -> np.ndarray:
        im = center_crop_to_square(img).resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        # ArcFace ONNX expects BGR order; PIL gives RGB
        arr = arr[:, :, ::-1]
        arr = (arr - 127.5) / 127.5
        return arr

    def __call__(self, batch_imgs: List[Image.Image]) -> np.ndarray:
        X = np.stack([self._pre(im) for im in batch_imgs], axis=0)  # N H W C
        X = np.transpose(X, (0, 3, 1, 2)).astype(np.float32)  # N C H W
        if hasattr(self.model, "_ctx_holder"):
            with self.model._ctx_holder():
                z = self.model.forward(X).astype(np.float32)
        else:
            # ArcFaceONNX from FaceAnalysis (no _ctx_holder)
            z = self.model.forward(X).astype(np.float32)
        return l2norm(z)


def embed_paths(paths: List[Path], embedder, batch: int, flip: bool) -> np.ndarray:
    N = len(paths)
    embs = []
    t0 = time.time()
    for s in range(0, N, batch):
        chunk = paths[s : s + batch]
        imgs = [load_rgb(p) for p in chunk]
        Z = embedder(imgs)
        if flip:
            fl = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs]
            Zf = embedder(fl)
            Z = l2norm(0.5 * (Z + Zf))
            del fl
        embs.append(Z)
        del imgs, Z
        gc.collect()
        done = min(N, s + batch)
        if done % (batch * 4) == 0 or done == N:
            dt = max(1e-6, time.time() - t0)
            print(f"[embed] {done}/{N} ({100*done/N:5.1f}%)  {done/dt:6.1f} img/s")
    return np.vstack(embs) if embs else np.zeros((0, 512), dtype=np.float32)


# ======================
# ==== EVALUATION =====
# ======================
def metrics(pred: np.ndarray, gold: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    acc = accuracy_score(gold, pred)
    p, r, f1, _ = precision_recall_fscore_support(
        gold, pred, average="weighted", zero_division=0
    )
    return {"acc": float(acc), "prec": float(p), "rec": float(r), "f1": float(f1)}


def eval_knn1(Ztr, ytr, Zva, yva):
    from sklearn.neighbors import KNeighborsClassifier

    clf = KNeighborsClassifier(n_neighbors=1, metric="cosine")
    clf.fit(Ztr, ytr)
    pred = clf.predict(Zva)
    return metrics(pred, yva)


def eval_prototypes(Ztr, ytr, Zva, yva):
    # Per-class mean embedding; cosine to prototypes
    class_to_vecs = {}
    for z, y in zip(Ztr, ytr):
        class_to_vecs.setdefault(y, []).append(z)
    proto = {c: l2norm(np.mean(v, axis=0, keepdims=True))[0] for c, v in class_to_vecs.items()}
    classes = list(proto.keys())
    P = np.stack([proto[c] for c in classes], axis=0)  # Cxd
    S = cosine(Zva, P)
    pred_idx = np.argmax(S, axis=1)
    pred = np.array([classes[i] for i in pred_idx])
    return metrics(pred, yva)


def eval_linear_svm(Ztr, ytr, Zva, yva):
    from sklearn.svm import LinearSVC

    clf = LinearSVC(
        C=SVM_C,
        class_weight="balanced" if SVM_BALANCED else None,
        dual=False,
        loss="squared_hinge",
    )
    clf.fit(Ztr, ytr)
    pred = clf.predict(Zva)
    return metrics(pred, yva)


def eval_logreg(Ztr, ytr, Zva, yva):
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(
        C=LOGREG_C,
        penalty="l2",
        max_iter=800,
        n_jobs=4,
        multi_class="multinomial",
        verbose=0,
    )
    clf.fit(Ztr, ytr)
    pred = clf.predict(Zva)
    return metrics(pred, yva)


def save_confusion(y_true, y_pred, classes: List[str], out_path: Path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    fig = plt.figure(figsize=(8, 6), dpi=200)
    vmax = np.percentile(cm, 99)
    plt.imshow(cm, cmap="magma", vmin=0.0, vmax=max(1e-8, vmax))
    plt.title("Normalized Confusion")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ===================
# ===== MAIN ========
# ===================
def main():
    t_start = time.time()
    data_root = Path(DATA_ROOT)
    out_dir = Path(OUT_DIR)
    ensure_dir(out_dir)

    tr_dir = data_root / "train"
    va_dir = data_root / "val"
    if not tr_dir.exists() or not va_dir.exists():
        raise FileNotFoundError("Expected DATA_ROOT/train and DATA_ROOT/val")

    paths_tr, labels_tr = list_imgs(tr_dir)
    paths_va, labels_va = list_imgs(va_dir)
    print(f"[data] train={len(paths_tr)} val={len(paths_va)} raw classes={len(set(labels_tr))}")

    # Filter classes
    from collections import Counter, defaultdict

    ct_tr, ct_va = Counter(labels_tr), Counter(labels_va)
    keep = {c for c in set(labels_tr) if ct_tr[c] >= MIN_TRAIN_PER_ID and ct_va.get(c, 0) >= MIN_VAL_PER_ID}
    if not keep:
        raise RuntimeError("No identities left after filtering; lower MIN_* thresholds.")
    tr_pairs = [(p, y) for p, y in zip(paths_tr, labels_tr) if y in keep]
    va_pairs = [(p, y) for p, y in zip(paths_va, labels_va) if y in keep]
    if MAX_TRAIN_PER_ID is not None:
        by = defaultdict(list)
        for p, y in tr_pairs:
            by[y].append((p, y))
        tr_pairs = [pair for y, items in by.items() for pair in (random.sample(items, MAX_TRAIN_PER_ID) if len(items) > MAX_TRAIN_PER_ID else items)]

    paths_tr = [p for p, _ in tr_pairs]
    labels_tr = [y for _, y in tr_pairs]
    paths_va = [p for p, _ in va_pairs]
    labels_va = [y for _, y in va_pairs]
    classes = sorted(list(set(labels_tr)))
    print(f"[keep] classes={len(classes)} train={len(paths_tr)} val={len(paths_va)} ")
    print(f"min_tr={MIN_TRAIN_PER_ID} max_tr={MAX_TRAIN_PER_ID} min_val={MIN_VAL_PER_ID}")

    embedder = ArcFaceEmbedder(size=ARCFACE_SIZE)
    print("[backbone] arcface_r100 | flip_TTA=%s | batch=%d" % (USE_FLIP_TTA, BATCH_EMB))

    # Embeddings
    emb_tr_path = out_dir / "emb_train.npy"
    emb_va_path = out_dir / "emb_val.npy"
    lab_tr_path = out_dir / "labels_train.npy"
    lab_va_path = out_dir / "labels_val.npy"

    if emb_tr_path.exists() and emb_va_path.exists():
        Ztr = np.load(emb_tr_path)
        Zva = np.load(emb_va_path)
        labels_tr = np.load(lab_tr_path, allow_pickle=True)
        labels_va = np.load(lab_va_path, allow_pickle=True)
        print("[cache] loaded cached embeddings.")
    else:
        Ztr = embed_paths(paths_tr, embedder, BATCH_EMB, USE_FLIP_TTA)
        Zva = embed_paths(paths_va, embedder, BATCH_EMB, USE_FLIP_TTA)
        np.save(emb_tr_path, Ztr)
        np.save(emb_va_path, Zva)
        np.save(lab_tr_path, np.array(labels_tr, dtype=object))
        np.save(lab_va_path, np.array(labels_va, dtype=object))
        print("[cache] embeddings saved.")

    results: Dict[str, Dict[str, float]] = {}

    # 1-NN
    print("[eval] 1-NN cosine ...")
    res_knn = eval_knn1(Ztr, labels_tr, Zva, labels_va)
    results["1nn"] = res_knn
    print("[acc] 1NN =", res_knn["acc"])

    # Prototypes (class mean)
    print("[eval] class prototypes ...")
    res_proto = eval_prototypes(Ztr, labels_tr, Zva, labels_va)
    results["prototypes"] = res_proto
    print("[acc] proto =", res_proto["acc"])

    # Linear SVM
    print("[eval] Linear SVM ...")
    res_svm = eval_linear_svm(Ztr, labels_tr, Zva, labels_va)
    results["svm"] = res_svm
    print("[acc] svm =", res_svm["acc"])

    # Multinomial LogReg
    print("[eval] multinomial LogReg ...")
    res_lr = eval_logreg(Ztr, labels_tr, Zva, labels_va)
    results["logreg"] = res_lr
    print("[acc] logreg =", res_lr["acc"])

    # Pick best for confusion matrix
    best_name = max(results.items(), key=lambda kv: kv[1]["acc"])[0]
    print("[best]", best_name, results[best_name])

    # Confusion matrix uses best classifier predictions
    pred_best = None
    if best_name == "1nn":
        from sklearn.neighbors import KNeighborsClassifier

        clf = KNeighborsClassifier(n_neighbors=1, metric="cosine").fit(Ztr, labels_tr)
        pred_best = clf.predict(Zva)
    elif best_name == "prototypes":
        class_to_vecs = {}
        for z, y in zip(Ztr, labels_tr):
            class_to_vecs.setdefault(y, []).append(z)
        proto = {c: l2norm(np.mean(v, axis=0, keepdims=True))[0] for c, v in class_to_vecs.items()}
        classes_proto = list(proto.keys())
        P = np.stack([proto[c] for c in classes_proto], axis=0)
        S = cosine(Zva, P)
        pred_idx = np.argmax(S, axis=1)
        pred_best = np.array([classes_proto[i] for i in pred_idx])
    elif best_name == "svm":
        from sklearn.svm import LinearSVC

        clf = LinearSVC(
            C=SVM_C,
            class_weight="balanced" if SVM_BALANCED else None,
            dual=False,
            loss="squared_hinge",
        ).fit(Ztr, labels_tr)
        pred_best = clf.predict(Zva)
    else:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(
            C=LOGREG_C,
            penalty="l2",
            max_iter=800,
            n_jobs=4,
            multi_class="multinomial",
        ).fit(Ztr, labels_tr)
        pred_best = clf.predict(Zva)

    save_confusion(labels_va, pred_best, classes, out_dir / "confusion_matrix.png")

    metrics_path = out_dir / "metrics.json"
    payload = {
        "backbone": "arcface_r100",
        "flip_tta": USE_FLIP_TTA,
        "min_train_per_id": MIN_TRAIN_PER_ID,
        "max_train_per_id": MAX_TRAIN_PER_ID,
        "min_val_per_id": MIN_VAL_PER_ID,
        "batch": BATCH_EMB,
        "train_images": len(labels_tr),
        "val_images": len(labels_va),
        "classes": len(classes),
        "results": results,
        "best": best_name,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    metrics_path.write_text(json.dumps(payload, indent=2))
    print("[done] metrics saved to", metrics_path.resolve())


if __name__ == "__main__":
    main()
