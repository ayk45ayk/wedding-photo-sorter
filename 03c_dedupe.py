"""
Stage 3c -- Post-scoring duplicate removal (similarity + time + score).

Runs AFTER scoring (03_embed_score), so we have both the CLIP embeddings and
each photo's album_score. Two frames are treated as the SAME MOMENT when their
embeddings are >= DEDUP_SIM_THRESHOLD cosine-similar AND were shot within
DEDUP_TIME_SEC seconds of each other. From each such group it keeps the best
DEDUP_KEEP_PER_BURST frame(s) by album_score (eyes open / smiling / aesthetic)
and flags the rest as duplicates in dedup_drop.json, which Stage 4 excludes.

Nothing is deleted or moved -- the drop list is advisory and re-runnable. Used
when DEDUP_AFTER_SCORING = True (the old sharpness-first 01_dedupe.py is skipped).

Run:  python 03c_dedupe.py    (after 03_embed_score.py, before 04_group.py)
"""
import csv
import json
from pathlib import Path

import numpy as np

import config
from common import (album_score, banner, capture_time, load_json, save_json,
                    write_csv)


def main() -> None:
    banner("STAGE 3c  -  dedup by similarity + time + score")
    emb_path = config.CACHE_DIR / "embeddings.npy"
    if not emb_path.exists():
        raise SystemExit("No embeddings -- run 03_embed_score.py first.")
    embeds = np.load(emb_path)
    paths = [Path(p) for p in
             json.loads((config.CACHE_DIR / "paths.json").read_text("utf-8"))]

    scores = {}
    sc_csv = config.LOG_DIR / "stage3_scores.csv"
    if sc_csv.exists():
        for r in csv.DictReader(open(sc_csv, encoding="utf-8")):
            scores[r["file"]] = float(r["aesthetic_score"])
    face_meta = load_json(config.CACHE_DIR / "face_meta.json", {})
    vip_map = load_json(config.CACHE_DIR / "vip_map.json", {})

    # Per-photo capture time + album score (reading EXIF time is cheap -- no
    # pixel decode).
    print(f"Reading capture times for {len(paths)} photos...")
    info = []
    for i, p in enumerate(paths):
        s, _ = album_score(p.name, scores, face_meta, vip_map)
        info.append({"idx": i, "name": p.name, "time": capture_time(p), "score": s})

    # Order by time so same-moment frames are adjacent, then greedily cluster:
    # a frame joins the running group if it's visually near-identical to the
    # previous frame AND shot close in time.
    info.sort(key=lambda r: (r["time"], r["name"]))
    thr, gap = config.DEDUP_SIM_THRESHOLD, config.DEDUP_TIME_SEC
    groups = []
    for r in info:
        if groups:
            prev = groups[-1][-1]
            cos = float(embeds[r["idx"]] @ embeds[prev["idx"]])  # embeds are L2-normalized
            if cos >= thr and (r["time"] - prev["time"]) <= gap:
                groups[-1].append(r)
                continue
        groups.append([r])

    keep_k = max(1, getattr(config, "DEDUP_KEEP_PER_BURST", 1))
    dropped, log = [], []
    for g in groups:
        if len(g) <= keep_k:
            continue
        ordered = sorted(g, key=lambda r: r["score"], reverse=True)
        keepers = {id(r) for r in ordered[:keep_k]}
        for r in g:
            keep = id(r) in keepers
            log.append({"group_size": len(g), "file": r["name"],
                        "album_score": round(r["score"], 2),
                        "decision": "KEEP" if keep else "duplicate"})
            if not keep:
                dropped.append(r["name"])

    save_json(config.CACHE_DIR / "dedup_drop.json", sorted(dropped))
    write_csv(config.LOG_DIR / "stage3c_dedupe.csv", log,
              ["group_size", "file", "album_score", "decision"])

    n_groups = sum(1 for g in groups if len(g) > 1)
    print(f"\n{n_groups} duplicate group(s) across {len(paths)} photos.")
    print(f"Flagged {len(dropped)} duplicate frame(s) (kept best {keep_k} per group "
          f"by album_score).")
    print(f"Survivors for grouping: {len(paths) - len(dropped)}")
    print(f"Drop list: {config.CACHE_DIR / 'dedup_drop.json'}")
    print(f"Log: {config.LOG_DIR / 'stage3c_dedupe.csv'}")


if __name__ == "__main__":
    main()
