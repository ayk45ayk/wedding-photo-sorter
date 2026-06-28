"""
Stage 0 -- Ingest: RAW pairing, junk filter, and event detection.

Run this FIRST, before 01_dedupe.py. It:
  * pairs RAW files with their JPEG siblings (by filename stem) and, for
    RAW-only shots, writes a JPEG proxy into WORKING_DIR so the rest of the
    pipeline can cull them -- the real RAW is carried via raw_map.json and
    copied alongside your final picks in Stage 5.
  * filters out junk (screenshots / WhatsApp / non-camera images) -> _rejects/junk.
  * splits everything into EVENTS using gaps in EXIF capture time
    (mehendi / haldi / sangeet / ceremony / reception, etc.) -> event_map.json.

Run:  python 00_ingest.py
"""
from datetime import datetime
from pathlib import Path

from PIL import Image
from tqdm import tqdm

import config
from common import (banner, capture_time, is_raw, list_images, raw_to_proxy,
                    safe_move, save_json, write_csv)


def camera_make_model(path: Path) -> str:
    try:
        exif = Image.open(path).getexif()
        make = str(exif.get(271, "")).strip()    # Make
        model = str(exif.get(272, "")).strip()    # Model
        return (make + " " + model).strip()
    except Exception:
        return ""


def long_edge(path: Path) -> int:
    try:
        with Image.open(path) as im:
            return max(im.size)
    except Exception:
        return 0


def pair_raws() -> dict:
    """Map proxy/JPEG filename -> RAW source path. Creates proxies for RAW-only."""
    all_files = [p for p in config.WORKING_DIR.rglob("*") if p.is_file()]
    raws = [p for p in all_files if is_raw(p)]
    jpeg_stems = {p.stem.lower(): p for p in all_files if p.suffix.lower() in config.IMAGE_EXTS}
    raw_map = {}
    made = 0
    for r in tqdm(raws, desc="raw pairing"):
        sibling = jpeg_stems.get(r.stem.lower())
        if sibling:
            raw_map[sibling.name] = str(r)          # JPEG exists -> just carry the RAW
        else:
            proxy = config.WORKING_DIR / (r.stem + ".jpg")
            if raw_to_proxy(r, proxy):
                raw_map[proxy.name] = str(r)
                made += 1
    if raws:
        print(f"  paired {len(raw_map)} RAWs ({made} proxies created for RAW-only shots)")
    return raw_map


def filter_junk() -> int:
    moved = 0
    for p in tqdm(list_images(config.WORKING_DIR), desc="junk filter"):
        has_cam = bool(camera_make_model(p))
        small = long_edge(p) < config.JUNK_MIN_LONG_EDGE
        # Conservative: only junk if it BOTH lacks camera EXIF AND is small,
        # so a real (if small) photo is never tossed on one signal alone.
        if (not has_cam) and small:
            safe_move(p, config.JUNK_DIR)
            moved += 1
    return moved


def detect_events() -> dict:
    imgs = list_images(config.WORKING_DIR)
    timed = sorted(((capture_time(p), p) for p in imgs), key=lambda t: t[0])
    gap = config.EVENT_GAP_MINUTES * 60
    events, cur = [], []
    last = None
    for t, p in timed:
        if last is not None and (t - last) > gap:
            events.append(cur); cur = []
        cur.append((t, p)); last = t
    if cur:
        events.append(cur)

    event_map, rows = {}, []
    for i, ev in enumerate(events):
        name = (config.EVENT_NAMES[i] if i < len(config.EVENT_NAMES)
                else f"event_{i+1}")
        start = datetime.fromtimestamp(ev[0][0]).strftime("%Y-%m-%d %H:%M")
        for _, p in ev:
            event_map[p.name] = name
        rows.append({"event": name, "photos": len(ev), "starts": start})
    write_csv(config.LOG_DIR / "stage0_events.csv", rows, ["event", "photos", "starts"])
    return event_map, rows


def main() -> None:
    banner("STAGE 0  -  ingest: RAW pairing / junk filter / events")
    if not config.WORKING_DIR.exists():
        raise SystemExit(f"WORKING_DIR does not exist: {config.WORKING_DIR}")

    raw_map = pair_raws()
    save_json(config.CACHE_DIR / "raw_map.json", raw_map)

    n_junk = filter_junk()
    print(f"Moved {n_junk} junk/non-camera images to {config.JUNK_DIR}")

    event_map, rows = detect_events()
    save_json(config.CACHE_DIR / "event_map.json", event_map)

    print(f"\nDetected {len(rows)} event(s):")
    for r in rows:
        print(f"  {r['event']:14s} {r['photos']:5d} photos   (from {r['starts']})")
    if not config.EVENT_NAMES:
        print("\nTip: set EVENT_NAMES in config.py to label these "
              "(e.g. ['mehendi','haldi','ceremony','reception']).")
    print(f"\nMaps cached to {config.CACHE_DIR}. Next: python 01_dedupe.py")


if __name__ == "__main__":
    main()
