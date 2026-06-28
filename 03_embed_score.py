"""
Stage 3 -- CLIP embeddings + aesthetic score (GPU), resumable.

Computes one CLIP embedding per surviving photo (cached) and an aesthetic score
(1-10) via the LAION aesthetic predictor head. Embeddings are reused by Stage 4.

Robustness:
  * RESUMABLE -- already-embedded photos are skipped, and progress is
    checkpointed to disk every few hundred images, so a crash/OOM at photo 4500
    doesn't cost you the first 4500.
  * CUDA-OOM SAFE -- if the GPU runs out of memory it clears the cache and
    retries the batch one image at a time instead of crashing.

Run:  python 03_embed_score.py    (safe to re-run; it picks up where it left off)
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import config
from common import banner, open_oriented, working_images, write_csv

CHECKPOINT_EVERY = 250   # save embeddings/paths to disk every N newly-processed images


class AestheticHead(nn.Module):
    """MLP from christophschuhmann/improved-aesthetic-predictor (ViT-L/14, 768-d)."""
    def __init__(self, input_size=768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.Dropout(0.1),
            nn.Linear(64, 16), nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x)


def load_aesthetic_head(device):
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights = config.CACHE_DIR / "aesthetic_l14.pth"
    if not weights.exists():
        print("Downloading aesthetic predictor weights (one time)...")
        try:
            urllib.request.urlretrieve(config.AESTHETIC_URL, weights)
        except Exception as e:
            print(f"  ! could not download aesthetic head ({e}); scores will be 0.")
            return None
    head = AestheticHead(768)
    head.load_state_dict(torch.load(weights, map_location=device))
    return head.to(device).eval()


def load_cache():
    """Return (paths:list[str], embeds:list[np.ndarray], scores:list[float])."""
    emb_p, path_p = config.CACHE_DIR / "embeddings.npy", config.CACHE_DIR / "paths.json"
    sc_p = config.CACHE_DIR / "scores.json"
    if emb_p.exists() and path_p.exists():
        paths = json.loads(path_p.read_text("utf-8"))
        embeds = list(np.load(emb_p))
        scores = json.loads(sc_p.read_text("utf-8")) if sc_p.exists() else [0.0] * len(paths)
        print(f"Resuming: {len(paths)} photos already embedded.")
        return paths, embeds, scores
    return [], [], []


def save_cache(paths, embeds, scores):
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.CACHE_DIR / "embeddings.npy", np.array(embeds, dtype=np.float32))
    (config.CACHE_DIR / "paths.json").write_text(json.dumps(paths), encoding="utf-8")
    (config.CACHE_DIR / "scores.json").write_text(json.dumps(scores), encoding="utf-8")


def main() -> None:
    banner("STAGE 3  -  CLIP embeddings + aesthetic score (resumable)")
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}"
          + (f"  ({torch.cuda.get_device_name(0)})" if device == "cuda" else
             "  (no CUDA found -- this will be slow!)"))

    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED)
    model = model.to(device).eval()
    head = load_aesthetic_head(device)

    paths, embeds, scores = load_cache()
    done = set(paths)
    todo = [p for p in working_images() if str(p) not in done]
    print(f"{len(todo)} new photos to embed (batch={config.CLIP_BATCH_SIZE})")

    def encode(batch_tensor):
        """Encode a stacked batch -> (normalized feats np, scores np). OOM-safe."""
        try:
            with torch.no_grad():
                x = batch_tensor.to(device)
                feats = model.encode_image(x).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)
                s = (head(feats).squeeze(-1).cpu().numpy() if head is not None
                     else np.zeros(len(batch_tensor)))
                return feats.cpu().numpy(), np.atleast_1d(s)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or len(batch_tensor) == 1:
                raise
            torch.cuda.empty_cache()
            # Fall back to one-at-a-time for this batch.
            fs, ss = [], []
            for i in range(len(batch_tensor)):
                f, s = encode(batch_tensor[i:i + 1])
                fs.append(f[0]); ss.append(s[0])
            return np.array(fs), np.array(ss)

    batch_imgs, batch_paths, since_ckpt = [], [], 0

    def flush():
        nonlocal since_ckpt
        if not batch_imgs:
            return
        feats, sc = encode(torch.stack(batch_imgs))
        for pth, f, s in zip(batch_paths, feats, sc):
            paths.append(str(pth)); embeds.append(f); scores.append(float(s))
        since_ckpt += len(batch_paths)
        batch_imgs.clear(); batch_paths.clear()
        if since_ckpt >= CHECKPOINT_EVERY:
            save_cache(paths, embeds, scores); since_ckpt = 0

    for p in tqdm(todo, desc="embedding"):
        try:
            batch_imgs.append(preprocess(open_oriented(p)))
            batch_paths.append(p)
        except Exception as e:
            print(f"  ! skipping {p.name}: {e}")
            continue
        if len(batch_imgs) >= config.CLIP_BATCH_SIZE:
            flush()
    flush()
    save_cache(paths, embeds, scores)

    rows = [{"file": Path(p).name, "aesthetic_score": round(s, 3)}
            for p, s in zip(paths, scores)]
    rows.sort(key=lambda r: r["aesthetic_score"], reverse=True)
    write_csv(config.LOG_DIR / "stage3_scores.csv", rows, ["file", "aesthetic_score"])

    print(f"\nEmbedded {len(paths)} photos total. Cached to {config.CACHE_DIR}")
    print(f"Scores (best first): {config.LOG_DIR / 'stage3_scores.csv'}")


if __name__ == "__main__":
    main()
