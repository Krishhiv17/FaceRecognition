"""
deep_faces_baseline.py
Strong closed-set face recognition baseline with ArcFace or FaceNet embeddings.

Layout expected:
  DATA_ROOT/
    train/<identity>/*.jpg|png|...
    val/<identity>/*.jpg|png|...

What it does:
- Try ArcFace (InsightFace, r100 from buffalo_l). If unavailable, fallback to FaceNet (facenet-pytorch)
- Batch-embed train & val (with optional flip TTA), L2-normalize
- Train Linear SVM on train embeddings; evaluate on val
- Also evaluate 1-NN (cosine) as a non-parametric baseline
- Save metrics, confusion matrix, and cached embeddings for reuse

Install (pick what you need):
  pip install insightface onnxruntime  # or onnxruntime-silicon on M1
  pip install facenet-pytorch torch torchvision
  pip install scikit-learn pillow numpy matplotlib
"""

# ---------------- CONFIG ----------------
DATA_ROOT      = "./indian_clean_closedset"
OUT_DIR        = "./deep_out_indian"

# Choose backbone preference; script auto-falls back from ARC -> FACENET if needed
PREFERRED_BACKBONE = "arcface_r100"     # "arcface_r100" or "facenet_vggface2"

# Embedding options
BATCH_SIZE     = 64
USE_FLIP_TTA   = True                   # average emb(img) and emb(flipped img)
RANDOM_SEED    = 42

# Image sizes & normalization per backbone
ARCFACE_SIZE   = 112                    # ArcFace training size
FACENET_SIZE   = 160                    # FaceNet training size

# Classifier options
SVM_C          = 1.0
SVM_BALANCED   = True
# ----------------------------------------

import os, io, gc, json, time, pickle, math
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

np.random.seed(RANDOM_SEED)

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
    # Pillow robust open
    with open(path, "rb") as f:
        return Image.open(io.BytesIO(f.read())).convert("RGB")

def hflip_np(arr: np.ndarray) -> np.ndarray:
    # arr: HxWxC
    return np.ascontiguousarray(arr[:, ::-1, :])

# ----------------- backbones -----------------
class ArcFaceEmbedder:
    """
    InsightFace ArcFace (r100) using onnxruntime via insightface.
    Input: RGB uint8 image, center-cropped to square, resized to 112, normalized to [-1,1].
    Output: 512-dim L2-normalized embedding (we still L2 norm again just in case).
    """
    def __init__(self, model_name="buffalo_l", backend="onnx"):
        try:
            import insightface
            from insightface.model_zoo import get_model
        except Exception as e:
            raise ImportError(f"insightface not available: {e}")

        # We load just the recognition model (r100 or r50 inside the pack). r100 has 512-d emb.
        # Direct model load:
        # r100.onnx is typically accessible as "arcface_r100_v1" inside buffalo_l
        import insightface
        pkg = insightface.app.face_analysis
        # Download model pack (cached under ~/.insightface)
        self.model = insightface.model_zoo.get_model('arcface_r100_v1')
        self.model.prepare(ctx_id=-1)  # CPU

        self.size = ARCFACE_SIZE

    def preprocess(self, img: Image.Image) -> np.ndarray:
        im = center_crop_to_square(img).resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        # ArcFace standard: (arr - 127.5)/127.5 -> [-1,1]
        arr = (arr - 127.5) / 127.5
        return arr  # HWC float32 in [-1,1]

    def __call__(self, batch_imgs: List[Image.Image]) -> np.ndarray:
        # batch to numpy
        arrs = [self.preprocess(im) for im in batch_imgs]
        X = np.stack(arrs, axis=0)  # N H W C
        # HWC -> NCHW for ArcFace model
        X = np.transpose(X, (0, 3, 1, 2)).astype(np.float32)  # N C H W
        with self.model._ctx_holder():
            embs = self.model.forward(X).astype(np.float32)  # (N,512)
        # L2 normalize
        embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        return embs

class FaceNetEmbedder:
    """
    FaceNet InceptionResnetV1 (facenet-pytorch, pretrained='vggface2').
    Input: RGB image, center-cropped, resized to 160, normalized to [-1,1] via (x-0.5)/0.5 after ToTensor.
    Output: 512-dim L2-normalized embedding.
    """
    def __init__(self):
        import torch
        from torchvision import transforms
        from facenet_pytorch import InceptionResnetV1

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = InceptionResnetV1(pretrained='vggface2', classify=False).eval().to(self.device)
        self.size = FACENET_SIZE
        self.tx = transforms.Compose([
            transforms.Resize((self.size, self.size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])  # [-1,1]
        ])

    def preprocess_tensor(self, imgs: List[Image.Image]):
        xb = self.torch.stack([self.tx(center_crop_to_square(im)) for im in imgs], dim=0).to(self.device)
        return xb

    def __call__(self, batch_imgs: List[Image.Image]) -> np.ndarray:
        torch = self.torch
        xb = self.preprocess_tensor(batch_imgs)
        with torch.no_grad():
            z = self.model(xb).cpu().numpy().astype(np.float32)
        z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        del xb
        return z

def build_embedder(preferred: str):
    """
    Returns (name, embedder), preferring ArcFace if available.
    """
    if preferred == "arcface_r100":
        try:
            emb = ArcFaceEmbedder()
            return "arcface_r100", emb
        except Exception as e:
            print(f"[warn] ArcFace unavailable: {e}\n        Falling back to FaceNet.")
            # fall back
            emb = FaceNetEmbedder()
            return "facenet_vggface2", emb
    else:
        # try FaceNet first
        try:
            emb = FaceNetEmbedder()
            return "facenet_vggface2", emb
        except Exception as e:
            print(f"[warn] FaceNet unavailable: {e}\n        Trying ArcFace.")
            emb = ArcFaceEmbedder()
            return "arcface_r100", emb

# ----------------- embedding runners -----------------
def embed_paths(paths: List[Path], embedder, batch=BATCH_SIZE, flip=USE_FLIP_TTA) -> np.ndarray:
    """
    Compute embeddings for a list of image paths with optional flip TTA.
    Returns (N, D) float32 L2-normalized embeddings.
    """
    N = len(paths)
    embs = None
    t0 = time.time()
    for s in range(0, N, batch):
        chunk = paths[s:s+batch]
        imgs = [load_rgb(p) for p in chunk]

        Z = embedder(imgs)  # (b,d)

        if flip:
            # Make a flipped copy per image & average embeddings
            fl = [Image.fromarray(hflip_np(np.asarray(im))) for im in imgs]
            Zf = embedder(fl)
            Z = 0.5 * (Z + Zf)
            # re-normalize after averaging
            Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)

        embs = Z if embs is None else np.vstack([embs, Z])
        del imgs, Z
        if flip:
            del fl
        gc.collect()

        done = min(N, s+batch)
        if done % (batch*10) == 0 or done == N:
            dt = max(1e-6, time.time() - t0)
            print(f"[embed] {done}/{N} ({100.0*done/N:5.1f}%)  {done/dt:6.1f} img/s", flush=True)
    return embs.astype(np.float32)

# ----------------- main -----------------
def main():
    np.random.seed(RANDOM_SEED)

    data_root = Path(DATA_ROOT)
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    tr_root = data_root / "train"
    va_root = data_root / "val"
    if not tr_root.exists() or not va_root.exists():
        raise FileNotFoundError("Expected DATA_ROOT/train and DATA_ROOT/val to exist.")

    tr_paths, tr_labels, classes = list_imgs(tr_root)
    va_paths, va_labels, _       = list_imgs(va_root)
    print(f"Train {len(tr_paths)} | Val {len(va_paths)} | Classes {len(classes)}")

    # map labels to ints
    cls_to_int = {c:i for i,c in enumerate(classes)}
    y_tr = np.array([cls_to_int[y] for y in tr_labels], dtype=np.int64)
    y_va = np.array([cls_to_int.get(y, -1) for y in va_labels], dtype=np.int64)

    # Build embedder
    name, embedder = build_embedder(PREFERRED_BACKBONE)
    print(f"[backbone] Using: {name}")

    # Cache paths
    emb_tr_path = out_dir / f"emb_{name}_train.npy"
    emb_va_path = out_dir / f"emb_{name}_val.npy"
    meta_path   = out_dir / f"emb_{name}_meta.json"

    if emb_tr_path.exists() and emb_va_path.exists():
        print("[cache] loading cached embeddings ...")
        Ztr = np.load(emb_tr_path)
        Zva = np.load(emb_va_path)
    else:
        print("[embed] computing train embeddings ...")
        Ztr = embed_paths(tr_paths, embedder, batch=BATCH_SIZE, flip=USE_FLIP_TTA)
        print("[embed] computing val embeddings ...")
        Zva = embed_paths(va_paths, embedder, batch=BATCH_SIZE, flip=USE_FLIP_TTA)
        # Save
        np.save(emb_tr_path, Ztr); np.save(emb_va_path, Zva)
        meta = {
            "backbone": name,
            "flip_tta": bool(USE_FLIP_TTA),
            "train_images": len(tr_paths),
            "val_images": len(va_paths),
            "classes": classes,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

    # ----------------- Classifiers -----------------
    results = {}

    # Linear SVM
    print("[clf] training Linear SVM ...")
    class_weight = 'balanced' if SVM_BALANCED else None
    svm = LinearSVC(C=SVM_C, class_weight=class_weight, random_state=RANDOM_SEED)
    svm.fit(Ztr, y_tr)
    pred_svm = svm.predict(Zva)
    acc = accuracy_score(y_va, pred_svm)
    p, r, f1, _ = precision_recall_fscore_support(y_va, pred_svm, average='weighted', zero_division=0)
    results["svm"] = {"acc": float(acc), "prec": float(p), "rec": float(r), "f1": float(f1)}
    print(f"[SVM ] Acc={acc:.4f} Prec={p:.4f} Rec={r:.4f} F1={f1:.4f}")

    # 1-NN cosine
    print("[clf] evaluating 1-NN (cosine) ...")
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine")
    knn.fit(Ztr, y_tr)
    pred_knn = knn.predict(Zva)
    acc_knn = accuracy_score(y_va, pred_knn)
    p, r, f1, _ = precision_recall_fscore_support(y_va, pred_knn, average='weighted', zero_division=0)
    results["1nn"] = {"acc": float(acc_knn), "prec": float(p), "rec": float(r), "f1": float(f1)}
    print(f"[1-NN] Acc={acc_knn:.4f} Prec={p:.4f} Rec={r:.4f} F1={f1:.4f}")

    # Pick the better model for CM
    if results["svm"]["acc"] >= results["1nn"]["acc"]:
        cm_pred = pred_svm
        best_name = f"{name}+SVM"
    else:
        cm_pred = pred_knn
        best_name = f"{name}+1NN"

    # ----------------- Confusion Matrix -----------------
    present_labels = sorted(list(set(y_va.tolist())))
    cm = confusion_matrix(y_va, cm_pred, labels=present_labels, normalize='true')
    fig = plt.figure(figsize=(max(6, len(present_labels)*0.35), max(6, len(present_labels)*0.35)))
    plt.imshow(cm, cmap='Blues')
    plt.title(f'Normalized Confusion Matrix ({best_name})')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.xticks(ticks=np.arange(len(present_labels)), labels=[classes[i] for i in present_labels], rotation=90)
    plt.yticks(ticks=np.arange(len(present_labels)), labels=[classes[i] for i in present_labels])
    plt.colorbar(); plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{name}.png", dpi=200)
    plt.close(fig)

    # ----------------- Report & save -----------------
    rep_svm = classification_report(y_va, pred_svm, target_names=classes, zero_division=0, output_dict=True)
    rep_knn = classification_report(y_va, pred_knn, target_names=classes, zero_division=0, output_dict=True)

    summary = {
        "backbone": name,
        "flip_tta": bool(USE_FLIP_TTA),
        "results": results,
        "best_model": best_name,
        "train_images": len(tr_paths),
        "val_images": len(va_paths),
        "num_classes": len(classes),
        "artifacts": {
            "emb_train_npy": str(emb_tr_path),
            "emb_val_npy": str(emb_va_path),
            "svm_pickle": str(out_dir / f"svm_{name}.pkl"),
            "knn_pickle": str(out_dir / f"knn_{name}.pkl"),
            "confusion_matrix_png": str(out_dir / f"confusion_matrix_{name}.png"),
            "metrics_json": str(out_dir / f"metrics_{name}.json"),
        }
    }

    # Persist models and metrics
    with open(out_dir / f"svm_{name}.pkl", "wb") as f:
        pickle.dump({"svm": svm, "classes": classes, "cls_to_int": cls_to_int}, f)
    with open(out_dir / f"knn_{name}.pkl", "wb") as f:
        pickle.dump({"knn": knn, "classes": classes, "cls_to_int": cls_to_int}, f)

    (out_dir / f"report_svm_{name}.json").write_text(json.dumps(rep_svm, indent=2))
    (out_dir / f"report_1nn_{name}.json").write_text(json.dumps(rep_knn, indent=2))
    (out_dir / f"metrics_{name}.json").write_text(json.dumps(summary, indent=2))

    print("Artifacts written to:", out_dir.resolve())

if __name__ == "__main__":
    main()
