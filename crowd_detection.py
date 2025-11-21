"""
crowd_recognizer.py
Multi-face (crowd) recognition over group photos using your closed-set gallery.

Expected layout:
  DATA_ROOT/
    train/<identity>/*.jpg|png|...
    val/<identity>/*.jpg|png|...
  crowd_input/
    *.jpg|jpeg|png...

Outputs (OUT_DIR):
  annotated/*.jpg       - crowd images with boxes + labels
  <image>.json          - per-image detections (boxes, scores, top-2 matches)
  crowd_results.csv     - one row per detected face (for spreadsheets)

Notes:
  - Defaults to FaceNet (facenet-pytorch). If insightface is installed,
    you can set BACKBONE = "arcface_r100".
  - MTCNN face detector is run on CPU to avoid Apple MPS pooling bug.
  - Unknown threshold is a cosine similarity cutoff; tune for your data.
"""

# ================== CONFIG ==================
DATA_ROOT        = "./indian_clean_closedset"   # your closed-set data (train/val)
CROWD_INPUT_DIR  = "./crowd_input"              # folder of group photos
OUT_DIR          = "./crowd_out"

BACKBONE         = "facenet_vggface2"           # "facenet_vggface2" | "arcface_r100"
USE_FLIP_TTA     = False                        # flip TTA per face crop
RANDOM_SEED      = 42

# Sizes & batches
FACENET_SIZE     = 160
ARCFACE_SIZE     = 112
BATCH_EMBEDS     = 128                          # batch for embedding face crops

# Prefer loading train (gallery) embeddings from your deep baseline cache:
GALLERY_CACHE_DIR = "./deep_out_indian_opt"     # set to None to always recompute

# Matching
TOPK_SHOW         = 2                           # store top-2 matches in JSON
UNKNOWN_THRESHOLD = 0.38                        # cosine threshold; < thresh => "unknown"

# Detection speed tweak
MAX_SIDE_FOR_DET  = 2048                        # shrink large images before MTCNN (keeps aspect)
# ============================================

import os, io, gc, json, csv, time, random, hashlib, imghdr
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from PIL import Image, ImageFile, ImageDraw
ImageFile.LOAD_TRUNCATED_IMAGES = True

np.random.seed(RANDOM_SEED); random.seed(RANDOM_SEED)

VALID_EXT = {".jpg", ".jpeg", ".png"}  # restrict to common formats


# ---------- utilities ----------
def list_imgs(root: Path) -> Tuple[List[Path], List[str], List[str]]:
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    paths, labels = [], []
    for c in classes:
        for p in (root/c).rglob("*"):
            if p.suffix.lower() in VALID_EXT:
                paths.append(p); labels.append(c)
    return paths, labels, classes

def robust_open(path: Path) -> Optional[Image.Image]:
    """Return RGB PIL.Image or None if unreadable/corrupt/non-image."""
    try:
        if path.stat().st_size == 0:
            return None
        # quick check: imghdr returns None if not an image (okay to still try PIL if ext is common)
        kind = imghdr.what(path)
        if kind is None and path.suffix.lower() not in VALID_EXT:
            return None

        img = Image.open(path)
        img.load()  # force decode
        return img.convert("RGB")
    except Exception:
        try:
            with open(path, "rb") as f:
                data = f.read()
            if not data:
                return None
            img = Image.open(io.BytesIO(data))
            img.load()
            return img.convert("RGB")
        except Exception:
            return None

def shrink_if_huge(img: Image.Image, max_side=2048) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / m
    return img.resize((int(w*scale), int(h*scale)), Image.BILINEAR)

def l2norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)

def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # (N,D) x (M,D)T -> (N,M); assumes inputs L2-normalized
    return a @ b.T

def draw_box_with_label(img: Image.Image, box, label: str, score: float, color=(0, 200, 0)):
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = [int(v) for v in box]
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    txt = f"{label} ({score:.2f})"
    # simple text background box
    pad = 4
    tw = draw.textlength(txt)
    th = 12
    y0 = max(0, y1 - th - pad)
    draw.rectangle([x1, y0, x1 + tw + 2*pad, y0 + th + pad//2], fill=color)
    draw.text((x1 + pad, y0 + 1), txt, fill=(0, 0, 0))
    return img


# ---------- backbones (lazy imports) ----------
class FaceNetEmbedder:
    """
    FaceNet InceptionResnetV1 (facenet-pytorch, pretrained='vggface2').
    Uses MPS on Apple Silicon if available (big speed win), else CUDA, else CPU.
    """
    def __init__(self, size=160):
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
        self.size = size
        self.tx = transforms.Compose([
            transforms.Resize((self.size, self.size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])  # [-1,1]
        ])
    def __call__(self, imgs: List[Image.Image]) -> np.ndarray:
        torch = self.torch
        xb = torch.stack([self.tx(im) for im in imgs], dim=0).to(self.device)
        with torch.no_grad():
            z = self.model(xb).cpu().numpy().astype(np.float32)
        del xb
        return l2norm(z)

class ArcFaceEmbedder:
    """
    ArcFace (insightface, arcface_r100_v1) via onnxruntime; runs on CPU/CoreML.
    """
    def __init__(self, size=112):
        try:
            from insightface import model_zoo
            self.model = model_zoo.get_model('arcface_r100_v1')
            self.model.prepare(ctx_id=-1)  # CPU/CoreML
        except Exception as e:
            raise ImportError(f"insightface not available: {e}")
        self.size = size
    def __call__(self, imgs: List[Image.Image]) -> np.ndarray:
        X = []
        for im in imgs:
            arr = np.asarray(im.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32)
            arr = (arr - 127.5) / 127.5
            X.append(arr)
        X = np.transpose(np.stack(X, axis=0), (0,3,1,2)).astype(np.float32)  # NCHW
        with self.model._ctx_holder():
            z = self.model.forward(X).astype(np.float32)
        return l2norm(z)

def build_embedder(name: str):
    if name == "arcface_r100":
        try:
            emb = ArcFaceEmbedder(size=ARCFACE_SIZE)
            return "arcface_r100", emb, ARCFACE_SIZE
        except Exception as e:
            print(f"[warn] ArcFace unavailable: {e}. Falling back to FaceNet.")
    emb = FaceNetEmbedder(size=FACENET_SIZE)
    return "facenet_vggface2", emb, FACENET_SIZE


# ---------- detector (MTCNN on CPU) ----------
class FaceDetectorAligner:
    """
    facenet_pytorch.MTCNN for detection + alignment; device='cpu' to avoid MPS pooling bug.
    """
    def __init__(self, out_size: int):
        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(
            image_size=out_size,
            margin=0,
            post_process=True,
            device="cpu",     # <---- FORCE CPU HERE
            keep_all=True
        )
        self.size = out_size

    def __call__(self, img: Image.Image):
        """
        Returns list of aligned PIL crops, list of boxes (x1,y1,x2,y2), and detection probs.
        """
        boxes, probs = self.mtcnn.detect(img)
        if boxes is None or len(boxes) == 0:
            return [], [], []
        faces = self.mtcnn.extract(img, boxes, save_path=None)  # (N,3,H,W) in [-1,1] torch tensor
        import torch
        faces = faces.clamp(-1, 1)
        faces = (faces * 0.5 + 0.5) * 255.0
        faces = faces.byte().cpu().numpy()  # N,3,H,W
        pil_faces = [Image.fromarray(np.transpose(f, (1,2,0))) for f in faces]  # to HWC PIL
        return pil_faces, boxes, probs


# ---------- gallery building / loading ----------
def try_load_cached_gallery(cache_dir: Path, preferred_name: str):
    """
    Try to load a cached train embedding file (emb_<backbone>_*_train.npy) and its meta JSON
    from your deep baseline run. If not found/usable, return None.
    """
    if cache_dir is None or not cache_dir.exists():
        return None
    cands = sorted(cache_dir.glob(f"emb_{preferred_name}_*_train.npy"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        # allow any backbone cache if preferred not present
        cands = sorted(cache_dir.glob("emb_*_train.npy"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        return None
    train_file = cands[0]
    meta_file  = Path(str(train_file).replace("_train.npy","_meta.json"))
    if not meta_file.exists():
        return None
    try:
        Ztr = np.load(train_file)
        meta = json.loads(meta_file.read_text())
        classes = meta.get("classes")
        backbone = meta.get("backbone","unknown")
        return {"Ztr": l2norm(Ztr.astype(np.float32)), "classes": classes, "backbone": backbone}
    except Exception:
        return None

def embed_gallery_from_train(data_root: Path, embedder, resize_to: int, flip: bool):
    """
    Compute gallery embeddings directly from DATA_ROOT/train.
    Returns Ztr, tr_labels(list), classes(list).
    """
    tr_paths, tr_labels, classes = list_imgs(data_root/"train")
    embs = []
    for s in range(0, len(tr_paths), BATCH_EMBEDS):
        chunk = tr_paths[s:s+BATCH_EMBEDS]
        imgs = []
        for p in chunk:
            im = robust_open(p)
            if im is None:  # skip broken
                continue
            imgs.append(im.resize((resize_to, resize_to), Image.BILINEAR))
        if not imgs:
            continue
        Z = embedder(imgs)
        if flip:
            fl = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs]
            Zf = embedder(fl)
            Z = l2norm(0.5*(Z + Zf))
            del fl
        embs.append(Z)
        del imgs, Z
        gc.collect()
    Ztr = np.vstack(embs).astype(np.float32) if embs else np.zeros((0,512), dtype=np.float32)
    return Ztr, tr_labels, classes


# ---------- main ----------
def main():
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir/"annotated"; ann_dir.mkdir(exist_ok=True, parents=True)

    data_root = Path(DATA_ROOT)
    crowd_dir = Path(CROWD_INPUT_DIR)
    if not crowd_dir.exists():
        raise FileNotFoundError(f"{CROWD_INPUT_DIR} not found.")

    # Build backbone + detector
    name, embedder, resize_to = build_embedder(BACKBONE)
    print(f"[backbone] {name} | size={resize_to} | flip_TTA={USE_FLIP_TTA}")
    detector = FaceDetectorAligner(out_size=resize_to)

    # Load gallery from cache if possible; else compute from train
    gallery = try_load_cached_gallery(Path(GALLERY_CACHE_DIR), preferred_name=name) if GALLERY_CACHE_DIR else None
    if gallery is not None and gallery.get("classes"):
        Ztr = gallery["Ztr"]
        classes = gallery["classes"]
        # rebuild tr_labels from filesystem (order must correspond to embedding order from cache—usually it does;
        # if you see weird labels, delete cache to force recompute)
        tr_paths, tr_labels, classes_fs = list_imgs(data_root/"train")
        if classes_fs != classes or Ztr.shape[0] != len(tr_labels):
            print("[warn] Cache/classes/count mismatch; recomputing gallery from train.")
            gallery = None
    if gallery is None:
        print("[gallery] building from train (this may take a while).")
        Ztr, tr_labels, classes = embed_gallery_from_train(data_root, embedder, resize_to, flip=USE_FLIP_TTA)
    else:
        # if we kept cache, tr_labels came from filesystem list above
        _, tr_labels, _ = list_imgs(data_root/"train")

    if Ztr.shape[0] == 0:
        raise RuntimeError("Empty gallery embeddings; check DATA_ROOT/train.")
    cls_to_int = {c:i for i,c in enumerate(classes)}

    # Iterate crowd images
    crowd_imgs = [p for p in crowd_dir.iterdir() if p.suffix.lower() in VALID_EXT]
    results_csv = out_dir/"crowd_results.csv"
    with open(results_csv, "w", newline="") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["image","face_idx","x1","y1","x2","y2","pred_label","cosine","second_label","second_cosine","final_label"])

        for img_path in sorted(crowd_imgs):
            try:
                img = robust_open(img_path)
                if img is None:
                    print(f"[crowd][skip] {img_path.name}: unreadable/non-image")
                    continue

                # optional acceleration for very large photos
                img = shrink_if_huge(img, max_side=MAX_SIDE_FOR_DET)

                faces, boxes, probs = detector(img)

                if len(faces) == 0:
                    img.save(ann_dir / img_path.name)
                    (out_dir / f"{img_path.stem}.json").write_text(json.dumps({"image": img_path.name, "faces": []}, indent=2))
                    print(f"[crowd] {img_path.name}: no faces")
                    continue

                # Embed faces in chunks
                embs_all = []
                for s in range(0, len(faces), BATCH_EMBEDS):
                    chunk = faces[s:s+BATCH_EMBEDS]
                    Z = embedder(chunk)
                    if USE_FLIP_TTA:
                        fl = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in chunk]
                        Zf = embedder(fl)
                        Z = l2norm(0.5*(Z + Zf))
                        del fl
                    embs_all.append(Z)
                    del Z
                    gc.collect()
                Zq = np.vstack(embs_all) if embs_all else np.zeros((0, Ztr.shape[1]), dtype=np.float32)

                # Cosine to gallery
                S = cosine(Zq, Ztr)  # (n_faces, n_gallery)
                best_idx = np.argmax(S, axis=1)
                best_sim = S[np.arange(S.shape[0]), best_idx]
                best_lab = [tr_labels[i] for i in best_idx]

                # second-best
                S[np.arange(S.shape[0]), best_idx] = -np.inf
                second_idx = np.argmax(S, axis=1)
                second_sim = S[np.arange(S.shape[0]), second_idx]
                second_lab = [tr_labels[i] for i in second_idx]

                # annotate + write
                ann = img.copy()
                dets = []
                for i, (box, lab, sim, lab2, sim2) in enumerate(zip(boxes, best_lab, best_sim, second_lab, second_sim)):
                    final_lab = lab if float(sim) >= UNKNOWN_THRESHOLD else "unknown"
                    draw_box_with_label(ann, box, final_lab, float(sim))
                    wr.writerow([
                        img_path.name, i,
                        int(box[0]), int(box[1]), int(box[2]), int(box[3]),
                        lab, float(sim), lab2, float(sim2), final_lab
                    ])
                    dets.append({
                        "box": [float(v) for v in box.tolist()],
                        "det_prob": float(probs[i]) if probs is not None else None,
                        "pred_label": lab,
                        "cosine": float(sim),
                        "second_label": lab2,
                        "second_cosine": float(sim2),
                        "final_label": final_lab
                    })

                ann.save(ann_dir / img_path.name)
                (out_dir / f"{img_path.stem}.json").write_text(json.dumps({"image": img_path.name, "faces": dets}, indent=2))
                print(f"[crowd] {img_path.name}: faces={len(faces)}")

            except Exception as e:
                print(f"[crowd][skip] {img_path.name}: {e}")
                continue

    print("Artifacts written to:", Path(OUT_DIR).resolve())

if __name__ == "__main__":
    main()
