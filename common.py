"""Shared helpers: image loading (incl. HEIC), EXIF time, safe moves, logging."""
from __future__ import annotations
import csv
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Enable HEIC/HEIF support transparently.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - HEIC just won't load if this fails
    pass

import config


def list_images(folder: Path) -> list[Path]:
    """All images directly in `folder` and its subfolders (skips our own output dirs)."""
    out = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTS:
            out.append(p)
    return sorted(out)


def sample_limit() -> int | None:
    """Effective cap on photos per stage, for fast dry runs / threshold tuning.
    Precedence: CLI `--limit N`  >  env `WPS_LIMIT`  >  config.SAMPLE_LIMIT."""
    argv = sys.argv
    if "--limit" in argv:
        try:
            return int(argv[argv.index("--limit") + 1])
        except (ValueError, IndexError):
            print("  ! --limit needs an integer, e.g. --limit 200; ignoring.")
    env = os.environ.get("WPS_LIMIT")
    if env and env.isdigit():
        return int(env)
    return getattr(config, "SAMPLE_LIMIT", None)


def working_images() -> list[Path]:
    """The set of photos a stage should process: everything in WORKING_DIR,
    capped to an EVENLY-SPACED sample when a limit is set (so a dry run still
    spans the whole day / all events instead of just the first N files)."""
    imgs = list_images(config.WORKING_DIR)
    lim = sample_limit()
    if lim and len(imgs) > lim:
        step = len(imgs) / lim
        imgs = [imgs[int(i * step)] for i in range(lim)]
        print(f"  [SAMPLE MODE] processing {len(imgs)} evenly-spaced photos "
              f"(--limit). Drop the flag for the full run.")
    return imgs


def open_oriented(path: Path) -> Image.Image:
    """Load an image as RGB with EXIF orientation APPLIED (so portrait shots
    aren't analyzed sideways). Use this everywhere instead of Image.open()."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)   # rotate per EXIF, then drop the tag
    return img.convert("RGB")


def load_rgb(path: Path, max_edge: int | None = None) -> Image.Image:
    """Oriented RGB PIL, optionally downscaled so its longest edge <= max_edge."""
    img = open_oriented(path)
    if max_edge:
        w, h = img.size
        scale = max_edge / max(w, h)
        if scale < 1.0:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    return img


def capture_time(path: Path) -> float:
    """EXIF DateTimeOriginal as a POSIX timestamp; falls back to file mtime."""
    try:
        img = Image.open(path)
        exif = img.getexif()
        # 36867 = DateTimeOriginal, 306 = DateTime
        for tag in (36867, 306):
            val = exif.get(tag)
            if val:
                return datetime.strptime(str(val), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    return path.stat().st_mtime


def laplacian_variance(gray: np.ndarray) -> float:
    """Sharpness proxy: variance of the Laplacian. Higher = sharper."""
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def clipped_fraction(gray: np.ndarray) -> float:
    """Fraction of pixels that are crushed black (<=8) or blown white (>=247)."""
    total = gray.size
    dark = int((gray <= 8).sum())
    bright = int((gray >= 247).sum())
    return (dark + bright) / total


def safe_move(src: Path, dest_dir: Path) -> Path:
    """Move src into dest_dir, never overwriting (adds _1, _2, ... on collision)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    i = 1
    while dest.exists():
        dest = dest_dir / f"{src.stem}_{i}{src.suffix}"
        i += 1
    shutil.move(str(src), str(dest))
    return dest


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def banner(text: str) -> None:
    print("\n" + "=" * 70 + f"\n  {text}\n" + "=" * 70)


# --------------------------------------------------------------------------
# RAW + JSON helpers (used by the ingest / recognition / export stages)
# --------------------------------------------------------------------------
def is_raw(path: Path) -> bool:
    return path.suffix.lower() in config.RAW_EXTS


def raw_to_proxy(raw_path: Path, dest: Path) -> bool:
    """Write a JPEG proxy for a RAW file (embedded preview if possible, else a
    demosaiced render). Returns True on success. Requires the `rawpy` package."""
    try:
        import rawpy
        with rawpy.imread(str(raw_path)) as raw:
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    dest.write_bytes(thumb.data)
                    return True
                arr = thumb.data  # bitmap thumb
            except Exception:
                arr = raw.postprocess(use_camera_wb=True, half_size=True)
        Image.fromarray(arr).convert("RGB").save(dest, quality=90)
        return True
    except Exception as e:  # pragma: no cover
        print(f"  ! could not make proxy for {raw_path.name}: {e}")
        return False


def load_json(path: Path, default=None):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {} if default is None else default


def save_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj), encoding="utf-8")


def album_score(name, scores, face_meta, vip_map):
    """Combined ranking score for a photo: aesthetic + VIP bonus + smile bonus
    - blink penalty. Returns (score, eyes_open_fraction). Shared by the dedup
    stage (03c) and the grouping stage (04)."""
    base = scores.get(name, 0.0)
    if vip_map.get(name):
        base += config.VIP_BONUS
    fm = face_meta.get(name)
    if not fm or fm.get("faces", 0) == 0:
        return base, 1.0
    bonus = config.SMILE_BONUS * fm["smile"]
    penalty = config.BLINK_PENALTY * (1.0 - fm["eyes_open"])
    return base + bonus - penalty, fm["eyes_open"]


# --------------------------------------------------------------------------
# Parallel processing for the CPU-bound stages (01 dedupe, 02 quality, 02b
# faces). Workers are SIDE-EFFECT-FREE: they only read an image and return a
# dict of numbers. All file moves / writes happen back in the main process,
# so a worker crash or a serial fallback can never double-move a file.
# --------------------------------------------------------------------------
def num_workers(cap: int | None = None) -> int:
    """How many processes to use. config.WORKERS (0 = auto = all logical cores),
    optionally capped (used to keep heavier per-worker stages in check)."""
    n = getattr(config, "WORKERS", 0)
    if not n or n <= 0:
        n = os.cpu_count() or 4
    if cap:
        n = min(n, cap)
    return max(1, n)


def init_cpu() -> None:
    """Worker initializer for OpenCV stages: pin each worker to a single inner
    thread so N processes don't oversubscribe the cores N x (cores) ways."""
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def parallel_map(worker, items, desc, initializer=None, initargs=(),
                 workers=None, chunksize=8):
    """Run `worker(item)` across processes, yielding results in input order.
    Falls back to a serial loop when workers<=1 or if the pool can't start
    (e.g. a library that won't spawn) -- results are identical either way."""
    from tqdm import tqdm
    items = list(items)
    n = workers if workers is not None else num_workers()
    if n <= 1 or len(items) <= 1:
        if initializer:
            initializer(*initargs)
        return [worker(it) for it in tqdm(items, desc=desc)]

    from concurrent.futures import ProcessPoolExecutor
    try:
        out = []
        with ProcessPoolExecutor(max_workers=n, initializer=initializer,
                                 initargs=initargs) as ex:
            for r in tqdm(ex.map(worker, items, chunksize=chunksize),
                          total=len(items), desc=f"{desc} (x{n})"):
                out.append(r)
        return out
    except Exception as e:
        print(f"  ! parallel pool failed ({e}); running serially instead.")
        if initializer:
            initializer(*initargs)
        return [worker(it) for it in tqdm(items, desc=desc)]


def hash_worker(path_str: str):
    """Stage 1 worker: perceptual hash + sharpness + capture time."""
    try:
        import imagehash
        p = Path(path_str)
        small = load_rgb(p, max_edge=config.RESIZE_FOR_ANALYSIS)
        gray = np.asarray(small.convert("L"))
        return {"path": path_str,
                "phash": str(imagehash.phash(small, hash_size=config.PHASH_SIZE)),
                "sharp": laplacian_variance(gray),
                "time": capture_time(p)}
    except Exception:
        return None


def quality_worker(path_str: str):
    """Stage 2 worker: sharpness + clipped-pixel fraction."""
    try:
        small = load_rgb(Path(path_str), max_edge=config.RESIZE_FOR_ANALYSIS)
        gray = np.asarray(small.convert("L"))
        return {"path": path_str,
                "sharp": laplacian_variance(gray),
                "clip": clipped_fraction(gray)}
    except Exception:
        return None


# --- Stage 2b faces: one MediaPipe landmarker per worker process ----------
_FACE_LM = None


def ensure_face_model() -> Path:
    """Download the FaceLandmarker model once (in the main process, before
    workers spawn, so there's no concurrent-download race)."""
    import urllib.request
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model = config.CACHE_DIR / "face_landmarker.task"
    if not model.exists():
        print("Downloading FaceLandmarker model (one time)...")
        urllib.request.urlretrieve(config.FACE_LANDMARKER_URL, model)
    return model


def init_faces() -> None:
    global _FACE_LM
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(config.CACHE_DIR / "face_landmarker.task")),
        output_face_blendshapes=True,
        num_faces=config.FACE_MAX,
        running_mode=vision.RunningMode.IMAGE,
    )
    _FACE_LM = vision.FaceLandmarker.create_from_options(opts)


def _blend(face_blendshapes, name: str) -> float:
    for cat in face_blendshapes:
        if cat.category_name == name:
            return float(cat.score)
    return 0.0


def face_worker(path_str: str):
    """Stage 2b worker: face count, eyes-open fraction, smile strength."""
    try:
        import mediapipe as mp
        p = Path(path_str)
        rgb = np.asarray(load_rgb(p, max_edge=config.FACE_RESIZE))
        result = _FACE_LM.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        shapes = result.face_blendshapes or []
        faces = len(shapes)
        if faces:
            eyes_open = sum(
                1 for fb in shapes
                if max(_blend(fb, "eyeBlinkLeft"), _blend(fb, "eyeBlinkRight"))
                < config.BLINK_THRESHOLD)
            smile = float(np.mean([(_blend(fb, "mouthSmileLeft")
                                    + _blend(fb, "mouthSmileRight")) / 2.0
                                   for fb in shapes]))
            eyes_open_frac = eyes_open / faces
        else:
            eyes_open_frac, smile = 1.0, 0.0
        return {"file": p.name, "faces": faces,
                "eyes_open": round(eyes_open_frac, 3), "smile": round(smile, 3)}
    except Exception:
        return None


# --------------------------------------------------------------------------
# Stage 3b: InsightFace app (GPU), reusable in the main process AND in each
# data-parallel worker process. Kept here (an importable module) so Windows
# 'spawn' can resolve the worker/initializer cleanly.
# --------------------------------------------------------------------------
_IF_APP = None


def register_cuda_dll_dirs() -> None:
    """Let onnxruntime-gpu find the CUDA 12 DLLs (cublasLt64_12.dll, cudnn,
    cudart...) that PyTorch already bundles, so the CUDA provider can load
    instead of silently falling back to CPU."""
    import os
    dirs = []
    try:
        import torch
        dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    except Exception:
        pass
    try:
        import glob
        import nvidia
        dirs += glob.glob(os.path.join(os.path.dirname(nvidia.__file__), "*", "bin"))
    except Exception:
        pass
    for d in dirs:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass


def build_insightface_app(verbose: bool = False):
    """A GPU FaceAnalysis loading only detection + recognition (we just need the
    embedding), with HEURISTIC cuDNN search. Used by main and each GPU worker."""
    register_cuda_dll_dirs()
    from insightface.app import FaceAnalysis
    import onnxruntime as ort
    if verbose:
        avail = ort.get_available_providers()
        print(f"onnxruntime providers available: {avail}")
        print("Using GPU (CUDA)" if "CUDAExecutionProvider" in avail else
              "!! CUDA provider NOT available -- running on CPU (slow). Fix: "
              "pip uninstall -y onnxruntime onnxruntime-gpu; pip install onnxruntime-gpu")
    else:
        ort.set_default_logger_severity(3)   # quiet the per-worker chatter
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    provider_options = [{"cudnn_conv_algo_search": "HEURISTIC"}, {}]
    only = ["detection", "recognition"]
    try:
        app = FaceAnalysis(name=config.INSIGHTFACE_MODEL, allowed_modules=only,
                           providers=providers, provider_options=provider_options)
    except TypeError:
        app = FaceAnalysis(name=config.INSIGHTFACE_MODEL, allowed_modules=only,
                           providers=providers)
    app.prepare(ctx_id=0, det_size=(config.FACE_DET_SIZE, config.FACE_DET_SIZE))
    return app


def init_insightface_worker() -> None:
    """ProcessPool initializer: build one GPU app per worker process."""
    global _IF_APP
    _IF_APP = build_insightface_app(verbose=False)


def insightface_worker(path_str: str):
    """Worker: detect + embed faces in ONE image. Returns (name, [emb,...]) with
    embeddings as plain float lists (cheap to pickle), or (name, None)."""
    try:
        p = Path(path_str)
        bgr = np.asarray(open_oriented(p))[:, :, ::-1]
        embs = [np.asarray(f.normed_embedding, dtype=np.float32).tolist()
                for f in _IF_APP.get(bgr)]
        return (p.name, embs)
    except Exception:
        return (Path(path_str).name, None)
