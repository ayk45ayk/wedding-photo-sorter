# Wedding Photo Sorter — 6000 → 300–600, fully local

A hybrid pipeline: **Python scripts** do the brutal automated cuts, ranking and
grouping on your **RTX 3050**; then you make the final taste call in **digiKam**
*or* a built-in browser GUI. Nothing leaves your laptop, nothing gets deleted —
rejects are *moved* into review folders you can undo.

## The funnel

| Step | Tool | ~6000 photos becomes |
|------|------|----------------------|
| 0. Ingest: RAW pairing, junk filter, event split | `00_ingest.py` | (organized) |
| 1. Burst removal by sharpness (only if `DEDUP_AFTER_SCORING=False`) | `01_dedupe.py` | ~3500–4000 |
| 2. Blur + bad-exposure cull | `02_quality.py` | ~2500–3000 |
| 2b. Faces / eyes-closed / smile | `02b_faces.py` | (annotated) |
| 3b. Face recognition + VIP matching | `03b_recognize.py` | (annotated, optional) |
| 3. CLIP embeddings + aesthetic score | `03_embed_score.py` | (scored) |
| 3c. Dedup by similarity + time + score (default; `DEDUP_AFTER_SCORING=True`) | `03c_dedupe.py` | duplicates flagged |
| 4. Scene grouping + near-twin clustering | `04_group.py` | grouped & ranked |
| 5. Auto-proposed balanced selection | `05_select.py` | **~300–600 draft** |
| —. XMP sidecars / HTML report (any time) | `export_xmp.py` / `report.py` | metadata + `report.html` |
| 6. Final taste call | **digiKam** *or* `review_app.py` | **your final album** |

---

## Setup (one time, on the RTX 3050 laptop)

1. Install **Python 3.12** from python.org — *not* 3.14, the ML libraries don't
   have wheels for it yet. Tick **"Add python.exe to PATH"** during install.
2. Copy this whole `wedding-photo-sorter` folder onto that laptop.
3. **Make a copy of your photos** into a working folder (e.g. `D:\Wedding\working_copy`).
   The scripts move rejects out of this folder — never point them at your only copy.
4. Edit `config.py`: set `WORKING_DIR` (the copy) and `OUTPUT_DIR`.
5. Open PowerShell in this folder and run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```
   It builds a `.venv`, installs CUDA PyTorch, and prints whether your GPU is
   visible. You want to see `CUDA available: True`.

## Running the pipeline

### Easiest: one click

Double-click **`run_all.bat`** in Explorer. It activates the environment and
runs every stage in order, stopping (and telling you how to resume) if anything
fails. That's the whole pipeline in one go.

From a terminal you get options:

```powershell
python run_all.py                 # full pipeline on all photos
python run_all.py --limit 200     # quick dry run on an evenly-spaced sample
python run_all.py --from embed     # resume starting at the CLIP stage
python run_all.py --skip recognize # skip a stage this run
python run_all.py --no-optional    # skip optional stages (recognize, xmp)
python run_all.py --pause          # pause after the quality cull for manual review
python run_all.py --plan           # just show what would run
```

Stage ids: `ingest dedupe quality faces recognize embed group select xmp report`.
If a stage fails, fix it and re-run with `--from <stage>` — earlier work is
cached (embeddings are resumable), so you don't repeat it.

> The one-click run does **not** stop for the optional "rescue good shots from
> _rejects" review unless you pass `--pause`. Either use `--pause`, or just
> check `report.html` / `_rejects\` afterward and move anything back by hand.

### Or run stage-by-stage

Activate the environment once per session, then run the stages in order:

```powershell
.\.venv\Scripts\Activate.ps1

python 00_ingest.py        # RAW pairing + junk filter + event split (run FIRST)
python 01_dedupe.py        # collapses bursts, keeps the sharpest frame
python 02_quality.py       # flags blurry / badly exposed; builds contact sheets
#   --> open _contact_sheets\ and drag any good shots back into the working folder
python 02b_faces.py        # faces + eyes-closed (blink) + smile (CPU, MediaPipe)
python 03b_recognize.py    # GPU: face recognition + VIP matching (optional)
python 03_embed_score.py   # GPU: CLIP embeddings + aesthetic score (RESUMABLE)
python 04_group.py         # event/scene groups + near-twin clustering + album score
python 05_select.py        # balanced 300-600 draft (per-event, VIP-aware) -> selection\
python export_xmp.py       # write star ratings/labels as XMP for digiKam/Lightroom
python report.py           # writes report.html (run any time to see progress)
python review_app.py       # OPTIONAL: browser GUI for the final click-to-keep pick
```

`03b_recognize.py` and `00_ingest.py`'s event/RAW data are **optional** — if you
skip them the pipeline still runs (single "all" event, no VIP boosting, no RAW
carry).

### Do a dry run first (recommended)

Before committing 30+ minutes to all 6000 photos, smoke-test the whole chain on
a small evenly-spaced sample with `--limit`:

```powershell
python 01_dedupe.py --limit 200
python 02_quality.py --limit 200
python 02b_faces.py --limit 200
python 03b_recognize.py --limit 200
python 03_embed_score.py --limit 200
python 04_group.py        # reads the cache, so it only sees the sampled set
python 05_select.py
python report.py
```

The sample is spread across the **whole timeline**, so every event is
represented — perfect for shaking out installs/model downloads and tuning
thresholds (`BLUR_THRESHOLD`, `PHASH_THRESHOLD`, etc.) fast. The flag applies to
the per-photo stages (`01`, `02`, `02b`, `03b`, `03`); `00_ingest.py` always
uses the full set so event detection stays accurate. You can also set
`SAMPLE_LIMIT` in `config.py` or `$env:WPS_LIMIT=200` instead of typing the flag
each time. Drop it for the real run.

> Tip: do the dry run against a *separate small copy* of WORKING_DIR if you
> don't want the sampled stages moving real rejects yet — or just move things
> back from `_rejects\` afterward (the logs tell you what went where).

`03_embed_score.py` is safe to re-run — if it's interrupted (crash, CUDA
out-of-memory, closed lid) it resumes from the last checkpoint and skips
photos it already embedded.

Everything lands in `OUTPUT_DIR` (folders nest under `<event>\` when multiple
events are detected):
- `_rejects\` — duplicates / blurry / exposure / junk (safety net; undo by moving back)
- `_contact_sheets\` — quick visual review of what got cut + the album preview
- `_logs\` — CSVs of every decision (`selection_worksheet.csv`, `final_selection.csv`, …)
- `_cache\` — embeddings + the `event_map`, `raw_map`, `identities`, `vip_map` JSONs
- `grouped\<event>\<category>\` — all survivors, ranked best-first per scene
- `selection\<event>\<category>\` — the auto-proposed ~300–600 draft (RAWs carried along)
- `report.html` — open in a browser for the whole-run summary

### Features
- **Ingest** (`00_ingest.py`): pairs RAW+JPEG (carries RAWs for your picks),
  proxies RAW-only shots, drops screenshots/non-camera junk, and splits photos
  into **events** by EXIF time gaps. Name them via `EVENT_NAMES`.
- **Eyes-closed / smile** (`02b_faces.py`): a blink heavily penalizes a photo so
  it sinks below the open-eyed near-twin; smiles get a small boost.
- **Face recognition + VIP** (`03b_recognize.py`): clusters people; match them to
  reference photos in `VIP_DIR` to boost shots of key people and *guarantee*
  `MIN_PER_VIP` of each in the final album.
- **EXIF orientation**: every stage loads photos rotated correctly.
- **Resume / OOM-safe** (`03_embed_score.py`): checkpoints and recovers;
  `CLIP_BATCH_SIZE` auto-halves on out-of-memory.
- **Near-twin clustering** (`04_group.py`): caps look-alikes per moment
  (`MAX_PER_CLUSTER`).
- **Auto selection** (`05_select.py`): per-event quotas via `CATEGORY_WEIGHTS`
  toward `TARGET_COUNT`; always keeps group shots (`>= GROUP_PROTECT_MIN_FACES`).
- **XMP sidecars** (`export_xmp.py`): writes star ratings + labels + keywords so
  digiKam/Lightroom inherit the scoring.
- **Review GUI** (`review_app.py`): local browser app for click-to-keep curation.

### VIP setup (optional, for `03b_recognize.py`)
Make a `vip\` folder next to your working copy with one **subfolder per person**,
a few clear face photos in each:
```
vip\Bride\*.jpg
vip\Groom\*.jpg
vip\Mother\*.jpg
```
Those people then get a score boost and a guaranteed minimum in the album.

## Step 6 — the final taste call (pick one, or use both)

**Option A — review GUI (`review_app.py`)**: a local browser app. Pick an
event + category, browse the ranked photos, click to keep/cut, then **Save** —
it writes `picks.csv` and a "Pick" XMP next to each kept original. Easiest if
you don't want to learn digiKam.

**Option B — digiKam + XMP sidecars**:
1. Run `export_xmp.py`, then install digiKam: https://www.digikam.org/download/
2. Point a digiKam collection at `WORKING_DIR` (sidecars with ratings live there).
3. Filter by **Rating ≥ 4** and the **"Pick"** tag to land on the curated set;
   promote/demote by hand. Use **People view → Scan for faces** for any extra
   coverage checks.

Either way, copy your final keeps into your album folder.

## Tuning (in `config.py`)

- Too many duplicates kept? Raise `PHASH_THRESHOLD` (e.g. 10–12).
- Good shots flagged as blurry? Lower `BLUR_THRESHOLD` (e.g. 40).
- CUDA out-of-memory on the 4GB 3050? Lower `CLIP_BATCH_SIZE` to 4 (Stage 3),
  or use `INSIGHTFACE_MODEL = "buffalo_s"` (Stage 3b).
- Want different album sections? Edit `SCENE_CATEGORIES` / `CATEGORY_WEIGHTS`.
- Events split wrong? Tune `EVENT_GAP_MINUTES`, or hard-label with `EVENT_NAMES`.
- Real photos wrongly tossed as junk? Lower `JUNK_MIN_LONG_EDGE`.
- VIPs under-represented? Raise `MIN_PER_VIP` / `VIP_BONUS`.
- CPU stages too slow / machine thrashing? The CPU-bound stages (`01`, `02`,
  `02b`) run in parallel across cores. `WORKERS = 0` uses all logical cores;
  set it to a number (e.g. `4`) to use fewer, or `1` to force single-process.

## Rough timings on an RTX 3050 (6000 JPEGs)

- Stages 1, 2, 2b (CPU): now **parallel across cores** — roughly Nx faster than
  before on an 8-core/16-thread Ryzen (the faces stage especially).
- Stage 3 (GPU, ViT-L/14): ~15–30 min.
- Stage 4 (GPU): a few minutes.

> ⚠️ These scripts were written on a different machine and **have not been run
> yet**. Expect to debug install/path issues together the first time on the
> RTX laptop — share any error output and we'll fix it.
