"""
Stage 4 -- Scene grouping, near-twin clustering & combined album score.

Using the cached CLIP embeddings (Stage 3) this:
  1. zero-shot sorts every photo into a wedding scene category,
  2. computes a combined album_score = aesthetic + smile bonus - blink penalty
     (using face_meta.json from Stage 2b, if present),
  3. clusters near-twins WITHIN each scene (shots that aren't exact bursts but
     still look almost identical), so the album doesn't get 30 variations of
     one pose, and
  4. writes ranked grouped/<category>/ folders + selection_worksheet.csv.

Run:  python 04_group.py
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import config
from common import album_score, banner, load_json, write_csv


def load_inputs():
    emb_path = config.CACHE_DIR / "embeddings.npy"
    if not emb_path.exists():
        raise SystemExit("No embeddings found -- run 03_embed_score.py first.")
    embeds = np.load(emb_path)
    paths = [Path(p) for p in json.loads((config.CACHE_DIR / "paths.json").read_text("utf-8"))]

    scores = {}
    sc_csv = config.LOG_DIR / "stage3_scores.csv"
    if sc_csv.exists():
        for r in csv.DictReader(open(sc_csv, encoding="utf-8")):
            scores[r["file"]] = float(r["aesthetic_score"])

    face_meta = {}
    fm = config.CACHE_DIR / "face_meta.json"
    if fm.exists():
        face_meta = json.loads(fm.read_text("utf-8"))
    else:
        print("  (no face_meta.json -- run 02b_faces.py for blink/smile/group "
              "awareness; continuing without it)")

    # Optional: event labels (Stage 0) and VIP membership (Stage 3b).
    event_map = {}
    em = config.CACHE_DIR / "event_map.json"
    if em.exists():
        event_map = json.loads(em.read_text("utf-8"))
    vip_map = {}
    vm = config.CACHE_DIR / "vip_map.json"
    if vm.exists():
        vip_map = json.loads(vm.read_text("utf-8"))
    return embeds, paths, scores, face_meta, event_map, vip_map


def cluster_scene(idxs, embeds, order):
    """Greedy near-twin clustering within one scene. `idxs` are global indices;
    `order` lists them best-first. Returns {global_idx: cluster_id}."""
    reps = []                  # (cluster_id, embedding) of each cluster's best shot
    cid_of = {}
    for gi in order:
        v = embeds[gi]
        best_cid, best_sim = None, -1.0
        for cid, rep in reps:
            sim = float(v @ rep)        # embeddings are L2-normalized -> cosine
            if sim > best_sim:
                best_sim, best_cid = sim, cid
        if best_sim >= config.SCENE_SIM_THRESHOLD:
            cid_of[gi] = best_cid
        else:
            new_cid = len(reps)
            reps.append((new_cid, v))
            cid_of[gi] = new_cid
    return cid_of


def main() -> None:
    banner("STAGE 4  -  scene grouping + clustering + album score")
    import open_clip

    embeds, paths, scores, face_meta, event_map, vip_map = load_inputs()
    multi_event = bool(event_map)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL)

    names = list(config.SCENE_CATEGORIES.keys())
    with torch.no_grad():
        txt = tokenizer([config.SCENE_CATEGORIES[n] for n in names]).to(device)
        tfeat = model.encode_text(txt).float()
        tfeat = (tfeat / tfeat.norm(dim=-1, keepdim=True)).cpu().numpy()

    assigned = (embeds @ tfeat.T).argmax(axis=1)   # scene per photo

    # Per-photo combined score + event + scene.
    combined = {}
    for i, p in enumerate(paths):
        s, eyes = album_score(p.name, scores, face_meta, vip_map)
        combined[i] = {"score": s, "eyes_open": eyes,
                       "scene": names[assigned[i]],
                       "event": event_map.get(p.name, "all")}

    # Exclude duplicates already flagged by 03c_dedupe (similarity + time +
    # score). Empty when running the sharpness-first mode (Stage 1 did the cut).
    dropped_names = set(load_json(config.CACHE_DIR / "dedup_drop.json", []))
    dropped = {i for i, p in enumerate(paths) if p.name in dropped_names}
    if dropped:
        print(f"Excluding {len(dropped)} duplicate frame(s) flagged by 03c_dedupe.")

    # Group indices by (event, scene); cluster near-twins WITHIN each bucket so
    # look-alikes from different events/scenes never merge.
    buckets = {}
    for i in range(len(paths)):
        if i in dropped:
            continue
        key = (combined[i]["event"], combined[i]["scene"])
        buckets.setdefault(key, []).append(i)

    if config.GROUPED_DIR.exists():
        shutil.rmtree(config.GROUPED_DIR)

    worksheet = []
    for (event, cat), idxs in buckets.items():
        order = sorted(idxs, key=lambda i: combined[i]["score"], reverse=True)
        cid_of = cluster_scene(idxs, embeds, order)
        out_dir = (config.GROUPED_DIR / event / cat) if multi_event else (config.GROUPED_DIR / cat)
        out_dir.mkdir(parents=True, exist_ok=True)
        for rank, gi in enumerate(order, start=1):
            p = paths[gi]
            sc = combined[gi]["score"]
            fm = face_meta.get(p.name, {})
            dest = out_dir / f"{rank:03d}_s{sc:04.1f}__{p.name}"
            if p.exists():
                shutil.copy2(p, dest)
            worksheet.append({
                "event": event, "category": cat, "rank": rank,
                "album_score": round(sc, 2),
                "aesthetic": round(scores.get(p.name, 0.0), 2),
                "faces": fm.get("faces", 0),
                "eyes_open": fm.get("eyes_open", 1.0),
                "smile": fm.get("smile", 0.0),
                "vips": "|".join(vip_map.get(p.name, [])),
                # cluster id is unique per (event, category) thanks to the prefix:
                "cluster": f"{event}/{cat}#{cid_of[gi]}",
                "file": p.name,
                "source_path": str(p),
            })

    write_csv(config.LOG_DIR / "selection_worksheet.csv", worksheet,
              ["event", "category", "rank", "album_score", "aesthetic", "faces",
               "eyes_open", "smile", "vips", "cluster", "file", "source_path"])

    print("\nPhotos per event / category:")
    for (event, cat), idxs in sorted(buckets.items()):
        cl = len({w["cluster"] for w in worksheet
                  if w["event"] == event and w["category"] == cat})
        print(f"  {event:12s} {cat:18s} {len(idxs):5d}   ({cl} distinct moments)")
    print(f"\nRanked, grouped photos: {config.GROUPED_DIR}")
    print(f"Worksheet: {config.LOG_DIR / 'selection_worksheet.csv'}")
    print("\nNext: run 05_select.py for an auto-proposed final set, "
          "then refine in digiKam or review_app.py.")


if __name__ == "__main__":
    main()
