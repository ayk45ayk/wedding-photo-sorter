"""
Stage 3b -- Face recognition, identity clustering & VIP matching (GPU).

Uses InsightFace to detect + embed every face, clusters them into people, and
matches those people against your reference photos in VIP_DIR. Outputs:
  * identities.json : { photo_filename: [identity_id, ...] }
  * vip_map.json    : { photo_filename: [vip_name, ...] }
  * _logs/stage3b_identities.csv (how often each person / VIP appears)

This powers VIP boosting and the "at least N shots of each key person" rule in
Stage 5. It is OPTIONAL -- if you skip it, the pipeline just runs without VIP
awareness. Run AFTER 02_quality.py (any time before 04_group.py).

Run:  python 03b_recognize.py
"""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

import config
from common import (banner, build_insightface_app, init_insightface_worker,
                    insightface_worker, list_images, num_workers, open_oriented,
                    save_json, working_images, write_csv)


def get_app():
    """Single GPU app for the main process (VIP refs + the 1-worker fallback)."""
    return build_insightface_app(verbose=True)


def embed_faces_parallel(paths, n):
    """Detect + embed across `n` InsightFace worker processes sharing the GPU.
    Each worker decodes + infers its own images, so one image's CPU-side face
    alignment overlaps another image's GPU inference -- filling the gaps that
    left a single stream at ~30% GPU. Falls back to 1 worker on OOM (handled by
    the caller)."""
    from concurrent.futures import ProcessPoolExecutor
    items = [str(p) for p in paths]
    faces = []
    with ProcessPoolExecutor(max_workers=n,
                             initializer=init_insightface_worker) as ex:
        for name, embs in tqdm(ex.map(insightface_worker, items, chunksize=16),
                               total=len(items), desc=f"detect faces (GPU x{n})"):
            if embs:
                for e in embs:
                    faces.append((name, np.asarray(e, dtype=np.float32)))
    return faces


def _load_bgr(p):
    """Decode + orient one image to a BGR array (runs on a worker thread)."""
    try:
        return p.name, np.asarray(open_oriented(p))[:, :, ::-1]  # RGB -> BGR
    except Exception as e:
        print(f"  ! skipping {p.name}: {e}")
        return p.name, None


def embed_faces_serial(app, paths):
    """Single-GPU-stream path (used when RECOGNIZE_GPU_WORKERS == 1, or as the
    OOM fallback). Image decoding (CPU) is overlapped with GPU inference via a
    BOUNDED prefetch thread pool, so the GPU isn't left idle waiting on decode.
    Only the main thread touches the ORT session, so inference stays single-
    stream (safe); the threads just decode ahead."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    workers = num_workers(cap=8)          # decode threads (I/O + JPEG decode)
    ahead = max(2, workers * 2)           # bounded look-ahead -> flat memory
    faces = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(paths)
        inflight = deque()
        for _ in range(ahead):            # prime the pipeline
            try:
                inflight.append(ex.submit(_load_bgr, next(it)))
            except StopIteration:
                break
        with tqdm(total=len(paths), desc=f"detect faces (decode x{workers})") as bar:
            while inflight:
                name, bgr = inflight.popleft().result()   # next decoded image
                try:                                       # keep the window full
                    inflight.append(ex.submit(_load_bgr, next(it)))
                except StopIteration:
                    pass
                bar.update(1)
                if bgr is None:
                    continue
                for f in app.get(bgr):                     # GPU inference (main thread)
                    faces.append((name, np.asarray(f.normed_embedding, dtype=np.float32)))
    return faces


def greedy_cluster(embs, sim_thresh):
    """Greedy cosine clustering -> list of cluster ids aligned with embs.
    Returns (labels, centroids)."""
    centroids, labels = [], []
    for v in embs:
        if centroids:
            sims = np.array([float(v @ c) for c in centroids])
            j = int(sims.argmax())
            if sims[j] >= sim_thresh:
                labels.append(j)
                # running-average centroid, renormalized
                centroids[j] = (centroids[j] + v)
                centroids[j] /= np.linalg.norm(centroids[j]) + 1e-9
                continue
        centroids.append(v.copy())
        labels.append(len(centroids) - 1)
    return labels, centroids


def load_vip_refs(app):
    """Average embedding per VIP from VIP_DIR/<name>/*.jpg."""
    refs = {}
    if not config.VIP_DIR.exists():
        print(f"  (no VIP_DIR at {config.VIP_DIR}; skipping VIP matching)")
        return refs
    for person in sorted(p for p in config.VIP_DIR.iterdir() if p.is_dir()):
        embs = []
        for img in list_images(person):
            try:
                bgr = np.asarray(open_oriented(img))[:, :, ::-1]
                got = app.get(bgr)
                if got:
                    embs.append(np.asarray(got[0].normed_embedding, dtype=np.float32))
            except Exception:
                pass
        if embs:
            mean = np.mean(embs, axis=0)
            refs[person.name] = mean / (np.linalg.norm(mean) + 1e-9)
            print(f"  VIP '{person.name}': {len(embs)} reference faces")
    return refs


def main() -> None:
    banner("STAGE 3b  -  face recognition + VIP matching")
    app = get_app()

    # Embed the (small) set of VIP reference faces FIRST, while we hold the main
    # app -- then we can free it before launching parallel GPU workers, so the
    # 4 GB card never has to hold the main app + N workers at the same time.
    vip_refs = load_vip_refs(app)

    paths = working_images()
    n = getattr(config, "RECOGNIZE_GPU_WORKERS", 1) or 1
    if n > 1:
        import gc
        del app                     # release the main session's VRAM
        gc.collect()
        print(f"Detecting faces with {n} parallel GPU workers...")
        try:
            faces = embed_faces_parallel(paths, n)
        except Exception as e:
            print(f"  ! {n}-worker GPU path failed ({e}); falling back to 1 worker.")
            faces = embed_faces_serial(get_app(), paths)
    else:
        faces = embed_faces_serial(app, paths)

    if not faces:
        print("No faces detected."); return

    names = [n for n, _ in faces]
    embs = [e for _, e in faces]
    labels, centroids = greedy_cluster(embs, config.IDENTITY_SIM)

    # photo -> set of identity ids
    identities = defaultdict(set)
    for (fname, _), lab in zip(faces, labels):
        identities[fname].add(int(lab))
    identities = {k: sorted(v) for k, v in identities.items()}

    # Match each identity centroid to a VIP (refs were embedded above).
    id_to_vip = {}
    for cid, c in enumerate(centroids):
        best_name, best_sim = None, config.IDENTITY_SIM
        for vname, vemb in vip_refs.items():
            s = float(c @ vemb)
            if s > best_sim:
                best_sim, best_name = s, vname
        if best_name:
            id_to_vip[cid] = best_name

    vip_map = {}
    for fname, ids in identities.items():
        vips = sorted({id_to_vip[i] for i in ids if i in id_to_vip})
        if vips:
            vip_map[fname] = vips

    save_json(config.CACHE_DIR / "identities.json", identities)
    save_json(config.CACHE_DIR / "vip_map.json", vip_map)

    person_counts = Counter()
    for ids in identities.values():
        for i in ids:
            person_counts[i] += 1
    rows = [{"identity": cid, "vip_name": id_to_vip.get(cid, ""),
             "photos": person_counts[cid]}
            for cid in sorted(person_counts, key=person_counts.get, reverse=True)]
    write_csv(config.LOG_DIR / "stage3b_identities.csv", rows,
              ["identity", "vip_name", "photos"])

    print(f"\nDetected {len(centroids)} distinct people across {len(identities)} photos.")
    if vip_refs:
        vip_photo_counts = Counter(v for vs in vip_map.values() for v in vs)
        print("VIP appearances:")
        for v in vip_refs:
            print(f"  {v:16s} {vip_photo_counts.get(v, 0)} photos")
    print(f"Caches: identities.json, vip_map.json in {config.CACHE_DIR}")


if __name__ == "__main__":
    main()
