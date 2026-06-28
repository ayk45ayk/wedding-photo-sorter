"""
Stage 2b -- Faces, eyes-closed (blink) & smile detection.

Runs MediaPipe FaceLandmarker (CPU) over the survivors and records, per photo:
  - faces        : how many faces were detected (drives group-photo protection)
  - eyes_open    : fraction of faces with BOTH eyes open (blink detection)
  - smile        : average smile strength across faces (0..1)

Results are cached to _cache/face_meta.json and logged to _logs/stage2b_faces.csv.
This does NOT move or cut anything -- the numbers feed the album score in Stage 4
and the protection rule in Stage 5. Run AFTER 02_quality.py.

Run:  python 02b_faces.py
"""
import config
from common import (banner, ensure_face_model, face_worker, init_faces,
                    num_workers, parallel_map, save_json, working_images,
                    write_csv)


def main() -> None:
    banner("STAGE 2b  -  faces / eyes-closed / smile")
    ensure_face_model()   # download once, before workers spawn

    images = working_images()
    print(f"Scanning {len(images)} survivors for faces")

    # Each MediaPipe worker is memory/thread-heavy, so cap the pool (rather than
    # using all logical cores) to avoid RAM pressure + thread oversubscription.
    results = parallel_map(face_worker, [str(p) for p in images], "faces",
                           initializer=init_faces, workers=num_workers(cap=8))

    meta, rows = {}, []
    for r in results:
        if not r:
            continue
        meta[r["file"]] = {"faces": r["faces"], "eyes_open": r["eyes_open"],
                           "smile": r["smile"]}
        rows.append(r)

    save_json(config.CACHE_DIR / "face_meta.json", meta)
    rows.sort(key=lambda r: (r["faces"], r["eyes_open"]))
    write_csv(config.LOG_DIR / "stage2b_faces.csv", rows,
              ["file", "faces", "eyes_open", "smile"])

    n_blink = sum(1 for r in rows if r["faces"] and r["eyes_open"] < 1.0)
    n_group = sum(1 for r in rows if r["faces"] >= config.GROUP_PROTECT_MIN_FACES)
    print(f"\nFaces found in {sum(1 for r in rows if r['faces'])} photos.")
    print(f"  {n_blink} photos have someone blinking (will be penalized in ranking).")
    print(f"  {n_group} large group shots (>= {config.GROUP_PROTECT_MIN_FACES} faces) "
          f"will be protected in selection.")
    print(f"Cache: {config.CACHE_DIR / 'face_meta.json'}")
    print(f"Log:   {config.LOG_DIR / 'stage2b_faces.csv'}")


if __name__ == "__main__":
    main()
