"""
beyond_raw_accuracy.py
Evaluate face recognition "beyond raw accuracy" in 5 buckets:
1) Lighting changes, 2) Image quality, 3) Occlusions, 4) Explainability (occlusion sensitivity),
5) Bias analysis (per-attribute subgroup metrics).

Layout expected:
  DATA_ROOT/
    train/<identity>/*.jpg|png|...
    val/<identity>/*.jpg|png|...

Outputs:
  OUT_DIR/
    baseline_metrics.json / .csv
    bucket_metrics.json   / .csv        (per bucket, per condition, plus Δ from baseline)
    examples/heatmaps_*.png             (explainability)
    grids/occlusion_examples.png        (quick occlusion sanity grid)
"""

# =======================
# ======  CONFIG  =======
# =======================
DATA_ROOT     = "./indian_clean_closedset"    # train/val folders inside
OUT_DIR       = "./beyond_out"                # all artifacts here

# Backbone: prefer FaceNet (stable). Set to "arcface_r100" if you have InsightFace.
BACKBONE      = "facenet_vggface2"            # "facenet_vggface2" | "arcface_r100"
USE_FLIP_TTA  = True
RANDOM_SEED   = 42

# Batch sizes (picked for M1 8GB; feel free to raise)
BATCH_FACENET = 128
BATCH_ARCFACE = 64

# Image sizes for each backbone
SIZE_FACENET  = 160
SIZE_ARCFACE  = 112

# Explainability
N_HEATMAP_EXAMPLES = 6      # number of val images to visualize
PATCH_SIZE         = 24     # sliding occlusion patch (square) for heatmaps
PATCH_STRIDE       = 12

# Bias analysis (optional)
# If using CelebA, set ATTR_FILE to ".../list_attr_celeba.csv" (must have 'Male', 'Young', etc.)
# For custom labels, provide attributes.csv with columns: image,group  (image filename only)
ATTR_FILE     = None  # e.g., "./celeba/list_attr_celeba.csv" or "./attributes.csv"
ATTR_COLUMN   = "Male" # For CelebA; ignored for custom attributes.csv (which uses 'group')

# =======================
# ======  IMPORTS  ======
# =======================
import os, io, gc, json, csv, math, time, random, hashlib
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFile, ImageEnhance, ImageFilter
ImageFile.LOAD_TRUNCATED_IMAGES = True

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

np.random.seed(RANDOM_SEED); random.seed(RANDOM_SEED)

# =======================
# ======  DATA I/O  =====
# =======================
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def list_imgs(root: Path) -> Tuple[List[Path], List[str], List[str]]:
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    paths, labels = [], []
    for c in classes:
        for p in (root/c).rglob("*"):
            if p.suffix.lower() in VALID_EXT:
                paths.append(p); labels.append(c)
    return paths, labels, classes

def load_rgb(path: Path) -> Image.Image:
    with open(path, "rb") as f:
        return Image.open(io.BytesIO(f.read())).convert("RGB")

def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    x0 = (w - s)//2; y0 = (h - s)//2
    return img.crop((x0, y0, x0+s, y0+s))

def pil_hflip(im: Image.Image) -> Image.Image:
    return im.transpose(Image.FLIP_LEFT_RIGHT)

# ==========================
# ======  BACKBONES   ======
# ==========================
class FaceNetEmbedder:
    """FaceNet InceptionResnetV1 (facenet-pytorch, pretrained='vggface2')."""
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

class ArcFaceEmbedder:
    """ArcFace r100 via InsightFace + onnxruntime (optional)."""
    def __init__(self, size=112):
        try:
            from insightface import model_zoo
            self.model = model_zoo.get_model('arcface_r100_v1')
            self.model.prepare(ctx_id=-1)  # CPU/CoreML EP
        except Exception as e:
            raise ImportError(f"insightface not available: {e}")
        self.size = size
    def _pre(self, img: Image.Image) -> np.ndarray:
        im = center_crop_to_square(img).resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        arr = (arr - 127.5) / 127.5
        return arr
    def __call__(self, batch_imgs: List[Image.Image]) -> np.ndarray:
        X = np.stack([self._pre(im) for im in batch_imgs], axis=0)  # N H W C
        X = np.transpose(X, (0,3,1,2)).astype(np.float32)          # N C H W
        with self.model._ctx_holder():
            z = self.model.forward(X).astype(np.float32)
        z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        return z

def build_embedder(name: str):
    if name == "arcface_r100":
        try:
            emb = ArcFaceEmbedder(size=SIZE_ARCFACE)
            resize = SIZE_ARCFACE
            batch = BATCH_ARCFACE
            return "arcface_r100", emb, resize, batch
        except Exception as e:
            print(f"[warn] ArcFace unavailable: {e}. Falling back to FaceNet.")
    emb = FaceNetEmbedder(size=SIZE_FACENET)
    return "facenet_vggface2", emb, SIZE_FACENET, BATCH_FACENET

# =========================================
# ======  EMBEDDING / INFERENCE CORE  =====
# =========================================
def embed_paths(paths: List[Path], embedder, batch: int, flip: bool) -> np.ndarray:
    N = len(paths)
    embs = None
    t0 = time.time()
    for s in range(0, N, batch):
        chunk = paths[s:s+batch]
        imgs = [load_rgb(p) for p in chunk]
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
        if done % (batch*8) == 0 or done == N:
            dt = max(1e-6, time.time() - t0)
            print(f"[embed] {done}/{N} ({100.0*done/N:5.1f}%)  {done/dt:6.1f} img/s", flush=True)
    return embs.astype(np.float32)

def eval_knn1(Ztr, y_tr, Zva, y_va) -> Dict[str,float]:
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine")
    knn.fit(Ztr, y_tr)
    pred = knn.predict(Zva)
    acc = accuracy_score(y_va, pred)
    p, r, f1, _ = precision_recall_fscore_support(y_va, pred, average='weighted', zero_division=0)
    return {"acc":float(acc), "prec":float(p), "rec":float(r), "f1":float(f1)}

# =======================================
# ======  PERTURBATION FUNCTIONS   ======
# =======================================
def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)

def adjust_contrast(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)

def add_gaussian_noise(img: Image.Image, sigma: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.normal(0, sigma, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def add_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def occlude_rect(img: Image.Image, x: int, y: int, w: int, h: int, color=(0,0,0)) -> Image.Image:
    arr = np.asarray(img).copy()
    H, W, _ = arr.shape
    x2, y2 = min(W, x+w), min(H, y+h)
    arr[y:y2, x:x2, :] = color
    return Image.fromarray(arr)

def simulate_occlusion(img: Image.Image, mode: str = "lower_strip") -> Image.Image:
    W, H = img.size
    if mode == "lower_strip":  # simulate mask on lower face
        h = H//3
        return occlude_rect(img, 0, H-h, W, h, color=(0,0,0))
    elif mode == "eyes_strip":
        h = H//5
        y = H//3
        return occlude_rect(img, 0, y, W, h, color=(0,0,0))
    elif mode == "random_box":
        sz = min(W,H)//3
        x = np.random.randint(0, W-sz+1); y = np.random.randint(0, H-sz+1)
        return occlude_rect(img, x, y, sz, sz, color=(0,0,0))
    else:
        return img

# ===========================================
# ======  EXPLAINABILITY (SALIENCY)   =======
# ===========================================
def occlusion_sensitivity_map(img: Image.Image, embedder, gallery_centroids: np.ndarray,
                              patch=24, stride=12) -> np.ndarray:
    """
    Model-agnostic explainability: slide a zero (black) square and see drop in similarity
    to the predicted class centroid. Returns a HxW heatmap (resized to input image grid).
    """
    base_emb = embedder([img])[0:1]        # (1,D)
    sims = (base_emb @ gallery_centroids.T).reshape(-1)  # to all classes
    pred_cls = int(np.argmax(sims))
    base_sim = float(sims[pred_cls])

    arr = np.asarray(img).copy()
    H, W, _ = arr.shape
    heat = np.zeros(( (H - patch)//stride + 1, (W - patch)//stride + 1 ), dtype=np.float32)

    # slide patch
    for i, y in enumerate(range(0, H - patch + 1, stride)):
        for j, x in enumerate(range(0, W - patch + 1, stride)):
            tmp = arr.copy()
            tmp[y:y+patch, x:x+patch, :] = 0
            im2 = Image.fromarray(tmp)
            emb2 = embedder([im2])[0:1]
            sim2 = float((emb2 @ gallery_centroids[pred_cls:pred_cls+1].T)[0,0])
            heat[i, j] = max(0.0, base_sim - sim2)  # positive drop -> important region
    # normalize to [0,1]
    if heat.max() > 1e-6:
        heat = heat / heat.max()
    return heat, pred_cls, base_sim

def overlay_heatmap(img: Image.Image, heat: np.ndarray, patch=24, stride=12, alpha=0.5) -> Image.Image:
    # upsample coarse heat to image size
    H, W = img.size[1], img.size[0]
    hh = (heat.shape[0]-1)*stride + patch
    ww = (heat.shape[1]-1)*stride + patch
    heat_img = Image.fromarray((heat*255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    heat_arr = np.asarray(heat_img).astype(np.float32) / 255.0
    # simple red overlay
    base = np.asarray(img).astype(np.float32)/255.0
    color = np.zeros_like(base); color[...,0] = heat_arr  # red channel
    out = (1-alpha)*base + alpha*color
    out = np.clip(out*255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)

# =======================================
# ======  BIAS (SUBGROUP) METRICS  ======
# =======================================
def read_attributes_map(attr_file: str) -> Optional[Dict[str, str]]:
    """
    Supports:
      - CelebA list_attr_celeba.csv: columns [image_id, 40 attributes ...], values -1/1
        We use ATTR_COLUMN to map to groups ('pos'/'neg').
      - Custom attributes.csv: 'image,group'
    Returns dict: filename -> group_name
    """
    if attr_file is None or not Path(attr_file).exists():
        return None
    attr_file = Path(attr_file)
    mapping = {}
    if attr_file.name.lower().endswith(".csv"):
        with open(attr_file, "r") as f:
            reader = csv.reader(f)
            rows = list(reader)
        header = rows[0]
        if "image" in header and "group" in header:
            # custom CSV
            idx_img = header.index("image")
            idx_grp = header.index("group")
            for r in rows[1:]:
                mapping[r[idx_img]] = r[idx_grp]
            return mapping
        else:
            # assume CelebA list_attr_celeba.csv
            # first col is image_id, others are attribute names with +/-1
            attr_names = header
            if attr_names[0].lower() not in ("image_id", "image", "img"):
                # some celebA CSVs have header on first line separately; fallback:
                # try pandas-like assumption:
                pass
            # re-read via delimiter any? (keep simple; common files are comma)
            # Find column
            if ATTR_COLUMN not in attr_names:
                print(f"[bias] attribute '{ATTR_COLUMN}' not found in header; found: {attr_names[:6]}...")
                return None
            col = attr_names.index(ATTR_COLUMN)
            for r in rows[1:]:
                fname = r[0]
                val = r[col].strip()
                try:
                    val_i = int(val)
                except:
                    continue
                mapping[fname] = f"{ATTR_COLUMN}={'pos' if val_i==1 else 'neg'}"
            return mapping
    return None

def subgroup_metrics(val_paths: List[Path], val_labels: List[str], classes: List[str],
                     Ztr: np.ndarray, y_tr: np.ndarray, embedder,
                     attr_map: Dict[str,str]) -> Dict[str, Dict[str,float]]:
    """Compute 1-NN metrics per subgroup. Images not in attr_map are ignored."""
    cls_to_int = {c:i for i,c in enumerate(classes)}
    # group images by attr group
    groups = {}
    for p, y in zip(val_paths, val_labels):
        key = attr_map.get(p.name) or attr_map.get(p.name.lower())
        if key is None: 
            continue
        groups.setdefault(key, []).append((p, y))
    results = {}
    for g, items in groups.items():
        paths_g = [p for p,_ in items]
        labels_g = [y for _,y in items]
        y_g = np.array([cls_to_int.get(y,-1) for y in labels_g], dtype=np.int64)
        if len(paths_g) == 0: 
            continue
        Zg = embed_paths(paths_g, embedder, batch=64, flip=USE_FLIP_TTA)
        knn = KNeighborsClassifier(n_neighbors=1, metric="cosine").fit(Ztr, y_tr)
        pred = knn.predict(Zg)
        acc = accuracy_score(y_g, pred)
        p, r, f1, _ = precision_recall_fscore_support(y_g, pred, average='weighted', zero_division=0)
        results[g] = {"acc":float(acc), "prec":float(p), "rec":float(r), "f1":float(f1), "n":int(len(paths_g))}
    return results

# =======================================
# ======  MAIN EXPERIMENT SCRIPT   ======
# =======================================
def main():
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/"examples").mkdir(exist_ok=True, parents=True)
    (out_dir/"grids").mkdir(exist_ok=True, parents=True)

    data_root = Path(DATA_ROOT)
    tr_root = data_root/"train"; va_root = data_root/"val"
    if not tr_root.exists() or not va_root.exists():
        raise FileNotFoundError("Expected DATA_ROOT/train and DATA_ROOT/val")

    tr_paths, tr_labels, classes = list_imgs(tr_root)
    va_paths, va_labels, _       = list_imgs(va_root)
    print(f"Train {len(tr_paths)} | Val {len(va_paths)} | Classes {len(classes)}")

    # Build embedder
    name, embedder, resize_to, batch = build_embedder(BACKBONE)
    print(f"[backbone] {name} | size={resize_to} | batch={batch} | flip_TTA={USE_FLIP_TTA}")

    # --- EMBEDDINGS & BASELINE ---
    print("[stage] embed train ...")
    Ztr = embed_paths(tr_paths, embedder, batch=batch, flip=USE_FLIP_TTA)
    print("[stage] embed val   ...")
    Zva = embed_paths(va_paths, embedder, batch=batch, flip=USE_FLIP_TTA)

    cls_to_int = {c:i for i,c in enumerate(classes)}
    y_tr = np.array([cls_to_int[y] for y in tr_labels], dtype=np.int64)
    y_va = np.array([cls_to_int.get(y,-1) for y in va_labels], dtype=np.int64)

    baseline = eval_knn1(Ztr, y_tr, Zva, y_va)
    print(f"[BASE] 1-NN cosine  Acc={baseline['acc']:.4f}  P={baseline['prec']:.4f}  R={baseline['rec']:.4f}  F1={baseline['f1']:.4f}")
    (out_dir/"baseline_metrics.json").write_text(json.dumps(baseline, indent=2))
    with open(out_dir/"baseline_metrics.csv", "w") as f:
        f.write("metric,value\n")
        for k,v in baseline.items(): f.write(f"{k},{v}\n")

    # Pre-load raw val RGBs once for perturbations (memory-friendly: stream)
    val_imgs_rgb = [load_rgb(p) for p in va_paths]

    # --- BUCKET 1: LIGHTING (brightness/contrast) ---
    lighting_settings = {
        "brightness": [0.6, 0.8, 1.2, 1.4],
        "contrast":   [0.6, 0.8, 1.2, 1.4],
    }

    def eval_on_aug(transform_fn, tag: str):
        Z = None
        for s in range(0, len(val_imgs_rgb), batch):
            chunk = val_imgs_rgb[s:s+batch]
            imgs = [transform_fn(center_crop_to_square(im)) for im in chunk]
            z = embedder(imgs)
            if USE_FLIP_TTA:
                fl = [pil_hflip(im) for im in imgs]
                zf = embedder(fl)
                z = 0.5*(z+zf); z /= (np.linalg.norm(z, axis=1, keepdims=True)+1e-8)
            Z = z if Z is None else np.vstack([Z, z])
            del imgs, z
            if USE_FLIP_TTA: del fl
            gc.collect()
        metr = eval_knn1(Ztr, y_tr, Z, y_va)
        metr["delta_acc"] = float(metr["acc"] - baseline["acc"])
        return metr

    bucket_results = {"lighting":{}, "quality":{}, "occlusion":{}, "explain":{}, "bias":{}}

    for b in lighting_settings["brightness"]:
        m = eval_on_aug(lambda im: adjust_brightness(im, b), f"bright_{b}")
        bucket_results["lighting"][f"brightness_{b}"] = m
        print(f"[LIGHT] brightness {b}: Acc={m['acc']:.4f} (Δ {m['delta_acc']:+.4f})")
    for c in lighting_settings["contrast"]:
        m = eval_on_aug(lambda im: adjust_contrast(im, c), f"contrast_{c}")
        bucket_results["lighting"][f"contrast_{c}"] = m
        print(f"[LIGHT] contrast   {c}: Acc={m['acc']:.4f} (Δ {m['delta_acc']:+.4f})")

    # --- BUCKET 2: IMAGE QUALITY (noise, blur, JPEG) ---
    quality_settings = {
        "gauss_noise_sigma": [5.0, 10.0, 20.0],
        "blur_radius":       [1.0, 2.0, 3.0],
        "jpeg_quality":      [90, 70, 50],
    }
    for sgm in quality_settings["gauss_noise_sigma"]:
        m = eval_on_aug(lambda im: add_gaussian_noise(im, sgm), f"noise_{sgm}")
        bucket_results["quality"][f"noise_sigma_{sgm}"] = m
        print(f"[QUAL ] noise σ={sgm}: Acc={m['acc']:.4f} (Δ {m['delta_acc']:+.4f})")
    for rad in quality_settings["blur_radius"]:
        m = eval_on_aug(lambda im: add_blur(im, rad), f"blur_{rad}")
        bucket_results["quality"][f"blur_r_{rad}"] = m
        print(f"[QUAL ] blur r={rad}: Acc={m['acc']:.4f} (Δ {m['delta_acc']:+.4f})")
    for q in quality_settings["jpeg_quality"]:
        m = eval_on_aug(lambda im: jpeg_compress(im, q), f"jpeg_{q}")
        bucket_results["quality"][f"jpeg_q_{q}"] = m
        print(f"[QUAL ] jpeg q={q}: Acc={m['acc']:.4f} (Δ {m['delta_acc']:+.4f})")

    # --- BUCKET 3: OCCLUSIONS ---
    occ_modes = ["lower_strip", "eyes_strip", "random_box"]
    for mode in occ_modes:
        m = eval_on_aug(lambda im, m=mode: simulate_occlusion(im, m), f"occ_{mode}")
        bucket_results["occlusion"][mode] = m
        print(f"[OCCL ] {mode:12}: Acc={m['acc']:.4f} (Δ {m['delta_acc']:+.4f})")

    # quick grid of occlusion examples
    grid = []
    for mode in occ_modes:
        im = center_crop_to_square(val_imgs_rgb[min(5, len(val_imgs_rgb)-1)])
        grid.append(simulate_occlusion(im, mode))
    W = 3*resize_to; H = resize_to
    grid_img = Image.new("RGB", (W, H))
    x=0
    for g in grid:
        grid_img.paste(g.resize((resize_to, resize_to), Image.BILINEAR), (x,0)); x+=resize_to
    grid_img.save(out_dir/"grids"/"occlusion_examples.png")

    # --- BUCKET 4: EXPLAINABILITY (Occlusion Sensitivity Heatmaps) ---
    # Build class centroids from train embeddings
    D = Ztr.shape[1]
    centroids = np.zeros((len(classes), D), dtype=np.float32)
    for i in range(len(classes)):
        msk = (y_tr == i)
        if msk.any():
            c = Ztr[msk].mean(axis=0)
            centroids[i] = c / (np.linalg.norm(c)+1e-8)

    # select a few val images to visualize
    sel_idx = np.linspace(0, len(va_paths)-1, N_HEATMAP_EXAMPLES, dtype=int).tolist()
    for k, idx in enumerate(sel_idx):
        base = center_crop_to_square(val_imgs_rgb[idx]).resize((resize_to, resize_to), Image.BILINEAR)
        heat, pred_cls, base_sim = occlusion_sensitivity_map(base, embedder, centroids,
                                                             patch=PATCH_SIZE, stride=PATCH_STRIDE)
        overlay = overlay_heatmap(base, heat, patch=PATCH_SIZE, stride=PATCH_STRIDE, alpha=0.5)
        overlay.save(out_dir/"examples"/f"heatmap_{k:02d}_pred-{classes[pred_cls]}_sim-{base_sim:.3f}.png")
    bucket_results["explain"]["method"] = "occlusion_sensitivity"
    bucket_results["explain"]["examples"] = int(len(sel_idx))

    # --- BUCKET 5: BIAS ANALYSIS (if attributes available) ---
    bias = {}
    attr_map = read_attributes_map(ATTR_FILE) if ATTR_FILE else None
    if attr_map:
        bias = subgroup_metrics(va_paths, va_labels, classes, Ztr, y_tr, embedder, attr_map)
        bucket_results["bias"]["groups"] = bias
        # simple bar plot (accuracy per group)
        if len(bias) >= 2:
            labels = list(bias.keys())
            accs   = [bias[g]["acc"] for g in labels]
            plt.figure(figsize=(max(6, 0.4*len(labels)), 4))
            plt.bar(labels, accs)
            plt.xticks(rotation=45, ha='right'); plt.ylabel("Accuracy"); plt.title("Subgroup accuracy")
            plt.tight_layout(); plt.savefig(out_dir/"bias_groups_accuracy.png", dpi=160); plt.close()
    else:
        bucket_results["bias"]["note"] = "No attributes file provided; supply CelebA list_attr_celeba.csv or custom attributes.csv."

    # --- SAVE ALL RESULTS ---
    (out_dir/"bucket_metrics.json").write_text(json.dumps(bucket_results, indent=2))
    # also a flat CSV for quick viewing
    with open(out_dir/"bucket_metrics.csv","w") as f:
        f.write("bucket,condition,metric,value,delta_acc\n")
        # lighting
        for k,v in bucket_results["lighting"].items():
            f.write(f"lighting,{k},acc,{v['acc']},{v['delta_acc']}\n")
        for k,v in bucket_results["quality"].items():
            f.write(f"quality,{k},acc,{v['acc']},{v['delta_acc']}\n")
        for k,v in bucket_results["occlusion"].items():
            f.write(f"occlusion,{k},acc,{v['acc']},{v['delta_acc']}\n")
    print("Artifacts written to:", out_dir.resolve())

if __name__ == "__main__":
    main()
