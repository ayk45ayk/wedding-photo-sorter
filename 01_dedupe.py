"""
Stage 1 -- Near-duplicate / burst removal.

Photographers fire 3-8 frames of the same moment. This clusters consecutive
near-identical frames and keeps the DEDUP_KEEP_PER_BURST sharpest as candidates;
the rest are moved to _rejects/duplicates (nothing is deleted -- you can move
them back). The best-LOOKING candidate (eyes open / smiling) is then chosen
downstream by album_score, since that data doesn't exist yet at dedup time.

Run:  python 01_dedupe.py
"""
from pathlib import Path

import imagehash

import config
from common import (banner, hash_worker, init_cpu, parallel_map, safe_move,
                    working_images, write_csv)


def main() -> None:
    banner("STAGE 1  -  near-duplicate / burst removal")
    if getattr(config, "DEDUP_AFTER_SCORING", False):
        print("DEDUP_AFTER_SCORING=True -> duplicates are removed AFTER scoring "
              "by 03c_dedupe.py (similarity + time + score). Stage 1 is skipped.")
        return
    images = working_images()
    print(f"Found {len(images)} images in {config.WORKING_DIR}")
    if not images:
        return

    # Compute hash + sharpness + capture time for every image (parallel).
    meta = []
    for m in parallel_map(hash_worker, [str(p) for p in images], "hashing",
                          initializer=init_cpu):
        if not m:
            continue
        m["path"] = Path(m["path"])
        m["phash"] = imagehash.hex_to_hash(m["phash"])
        meta.append(m)

    # Order by capture time so bursts sit next to each other, then cluster:
    # a frame joins the previous cluster if it's visually close AND close in time.
    meta.sort(key=lambda m: (m["time"], m["path"].name))
    clusters: list[list[dict]] = []
    for m in meta:
        if clusters:
            prev = clusters[-1][-1]
            close_look = (m["phash"] - prev["phash"]) <= config.PHASH_THRESHOLD
            close_time = (m["time"] - prev["time"]) <= config.BURST_GAP_SEC
            if close_look and close_time:
                clusters[-1].append(m)
                continue
        clusters.append([m])

    # Sharpness-first mode: trim each burst to its K SHARPEST frames now (cheaper
    # downstream, but the keeper is the sharpest -- not necessarily the best
    # expression). The score-aware alternative is 03c_dedupe.py.
    keep_k = max(1, getattr(config, "DEDUP_KEEP_PER_BURST", 1))
    log, moved = [], 0
    for cl in clusters:
        if len(cl) <= keep_k:
            continue
        ordered = sorted(cl, key=lambda m: m["sharp"], reverse=True)
        keepers = {id(m) for m in ordered[:keep_k]}
        for m in cl:
            is_keep = id(m) in keepers
            log.append({
                "cluster_size": len(cl),
                "file": m["path"].name,
                "sharpness": round(m["sharp"], 1),
                "decision": "KEEP" if is_keep else "moved->duplicates",
            })
            if not is_keep:
                safe_move(m["path"], config.DUP_DIR)
                moved += 1

    write_csv(config.LOG_DIR / "stage1_duplicates.csv", log,
              ["cluster_size", "file", "sharpness", "decision"])
    burst_clusters = sum(1 for cl in clusters if len(cl) > 1)
    print(f"\n{burst_clusters} burst groups found. Moved {moved} duplicate frames "
          f"to {config.DUP_DIR}")
    print(f"Survivors remaining: {len(images) - moved}")
    print(f"Log: {config.LOG_DIR / 'stage1_duplicates.csv'}")


if __name__ == "__main__":
    main()
