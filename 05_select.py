"""
Stage 5 -- Auto final selection (a balanced 300-600 draft, event-aware).

Reads the Stage 4 worksheet and proposes a curated album:
  * splits the target across EVENTS proportionally to how many photos each has,
  * within each event applies per-category quotas (config.CATEGORY_WEIGHTS),
  * keeps at most MAX_PER_CLUSTER near-twins per moment,
  * ALWAYS keeps large group shots (>= GROUP_PROTECT_MIN_FACES faces),
  * guarantees >= MIN_PER_VIP shots of each VIP (from Stage 3b),
  * carries the paired RAW file (Stage 0) alongside each pick, and
  * keeps the grand total within [TARGET_MIN, TARGET_MAX].

Picks are COPIED into selection/<event>/<category>/ (originals untouched) and
listed in _logs/final_selection.csv.

Run:  python 05_select.py
"""
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import config
from common import banner, load_json, write_csv


def load_worksheet():
    path = config.LOG_DIR / "selection_worksheet.csv"
    if not path.exists():
        raise SystemExit("No worksheet -- run 04_group.py first.")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["album_score"] = float(r["album_score"])
        r["faces"] = int(r["faces"])
        r["event"] = r.get("event", "all")
        r["vips"] = [v for v in r.get("vips", "").split("|") if v]
        r["protected"] = r["faces"] >= config.GROUP_PROTECT_MIN_FACES
    return rows


def cap_per_cluster(rows):
    """Keep at most MAX_PER_CLUSTER best-scored rows per cluster (cluster id
    already encodes event+category, so it's globally unique)."""
    rows = sorted(rows, key=lambda r: r["album_score"], reverse=True)
    seen, kept = Counter(), []
    for r in rows:
        if seen[r["cluster"]] < config.MAX_PER_CLUSTER:
            seen[r["cluster"]] += 1
            kept.append(r)
    return kept


def quotas(categories, target):
    total_w = sum(config.CATEGORY_WEIGHTS.get(c, 1.0) for c in categories)
    return {c: max(1, round(target * config.CATEGORY_WEIGHTS.get(c, 1.0) / total_w))
            for c in categories}


def select_event(erows, target, take, count_in):
    """Fill one event up to `target`: protected first, then per-category quota."""
    cats = sorted({r["category"] for r in erows})
    quota = quotas(cats, target)
    by_cat = {c: sorted([r for r in erows if r["category"] == c],
                        key=lambda r: r["album_score"], reverse=True) for c in cats}
    for c in cats:                       # protected group shots
        for r in by_cat[c]:
            if r["protected"]:
                take(r, must_keep=True)
    for c in cats:                       # quota fill, best-first
        for r in by_cat[c]:
            if count_in(c, erows) >= quota[c]:
                break
            take(r)


def main() -> None:
    banner("STAGE 5  -  auto final selection (event-aware)")
    rows = cap_per_cluster(load_worksheet())
    raw_map = load_json(config.CACHE_DIR / "raw_map.json", {})

    by_event = defaultdict(list)
    for r in rows:
        by_event[r["event"]].append(r)
    multi_event = not (len(by_event) == 1 and "all" in by_event)

    selected, sel_ids, must_keep_set = [], set(), set()

    def take(r, must_keep=False):
        rid = r["source_path"]
        if rid not in sel_ids:
            sel_ids.add(rid); selected.append(r)
        if must_keep:
            must_keep_set.add(rid)

    def count_in(cat, erows):
        ev = erows[0]["event"] if erows else None
        return sum(1 for s in selected if s["category"] == cat and s["event"] == ev)

    # 1) Allocate the global target across events by photo volume, then select.
    total = sum(len(v) for v in by_event.values()) or 1
    for ev, erows in by_event.items():
        ev_target = max(1, round(config.TARGET_COUNT * len(erows) / total))
        select_event(erows, ev_target, take, count_in)

    # 2) Guarantee minimum coverage per VIP (across all events).
    vip_have = Counter(v for s in selected for v in s["vips"])
    for vip in {v for r in rows for v in r["vips"]}:
        if vip_have[vip] >= config.MIN_PER_VIP:
            continue
        cands = sorted([r for r in rows if vip in r["vips"]
                        and r["source_path"] not in sel_ids],
                       key=lambda r: r["album_score"], reverse=True)
        for r in cands:
            if vip_have[vip] >= config.MIN_PER_VIP:
                break
            take(r, must_keep=True)
            vip_have.update(r["vips"])

    # 3) Top up to the minimum with best leftovers anywhere.
    if len(selected) < config.TARGET_MIN:
        for r in sorted([r for r in rows if r["source_path"] not in sel_ids],
                        key=lambda r: r["album_score"], reverse=True):
            if len(selected) >= config.TARGET_MIN:
                break
            take(r)

    # 4) If over the maximum, drop lowest-scored pics that aren't must-keep.
    if len(selected) > config.TARGET_MAX:
        for r in sorted([r for r in selected if r["source_path"] not in must_keep_set],
                        key=lambda r: r["album_score"]):
            if len(selected) <= config.TARGET_MAX:
                break
            selected.remove(r); sel_ids.discard(r["source_path"])

    # Copy out (+ carry RAWs), ranked within each event/category.
    if config.SELECTION_DIR.exists():
        shutil.rmtree(config.SELECTION_DIR)
    selected.sort(key=lambda r: (r["event"], r["category"], -r["album_score"]))
    out_rows, rank_ctr, n_raw = [], Counter(), 0
    for r in selected:
        ev, c = r["event"], r["category"]
        rank_ctr[(ev, c)] += 1
        rank = rank_ctr[(ev, c)]
        out_dir = (config.SELECTION_DIR / ev / c) if multi_event else (config.SELECTION_DIR / c)
        out_dir.mkdir(parents=True, exist_ok=True)
        src = Path(r["source_path"])
        stem = f"{rank:03d}_s{r['album_score']:04.1f}__{src.stem}"
        if src.exists():
            shutil.copy2(src, out_dir / (stem + src.suffix))
        raw = raw_map.get(r["file"])
        if raw and Path(raw).exists():
            shutil.copy2(raw, out_dir / (stem + Path(raw).suffix))
            n_raw += 1
        out_rows.append({"event": ev, "category": c, "rank": rank,
                         "album_score": round(r["album_score"], 2),
                         "faces": r["faces"], "vips": "|".join(r["vips"]),
                         "protected": r["source_path"] in must_keep_set,
                         "file": r["file"], "raw": Path(raw).name if raw else ""})

    write_csv(config.LOG_DIR / "final_selection.csv", out_rows,
              ["event", "category", "rank", "album_score", "faces", "vips",
               "protected", "file", "raw"])

    print(f"\nSelected {len(selected)} photos "
          f"(target {config.TARGET_COUNT}, range {config.TARGET_MIN}-{config.TARGET_MAX}).")
    if n_raw:
        print(f"Carried {n_raw} paired RAW files alongside the picks.")
    vip_final = Counter(v for s in selected for v in s["vips"])
    if vip_final:
        print("VIP coverage:", dict(vip_final))
    print("Per event:")
    for ev in sorted(by_event):
        got = sum(1 for s in selected if s["event"] == ev)
        print(f"  {ev:14s} {got:4d}")
    print(f"\nDraft album: {config.SELECTION_DIR}")
    print(f"List: {config.LOG_DIR / 'final_selection.csv'}")
    print("Refine in digiKam, or run review_app.py for the click-to-star GUI.")


if __name__ == "__main__":
    main()
