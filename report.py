"""
HTML run report -- a single scrollable page summarizing the whole pipeline:
counts at each stage, what got cut and why (with the contact sheets), the
per-category breakdown, and a preview montage of the auto-selected album.

Run it any time after the stages you've completed:  python report.py
Then open OUTPUT_DIR/report.html in your browser.
"""
import csv
import html
from collections import Counter
from pathlib import Path

import config
from common import banner, list_images, load_rgb


def read_csv(path: Path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


def count_files(folder: Path) -> int:
    return len(list_images(folder)) if folder.exists() else 0


def montage(paths, out_path: Path, cols=8, thumb=180):
    from PIL import Image
    if not paths:
        return False
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (245, 245, 245))
    for i, p in enumerate(paths):
        try:
            im = load_rgb(p, max_edge=thumb)
            x = (i % cols) * thumb + (thumb - im.width) // 2
            y = (i // cols) * thumb + (thumb - im.height) // 2
            sheet.paste(im, (x, y))
        except Exception:
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=85)
    return True


def bar(label, value, total, color="#7c4dff"):
    pct = (value / total * 100) if total else 0
    return (f'<div class="row"><span class="lbl">{html.escape(label)}</span>'
            f'<span class="bar"><span style="width:{pct:.1f}%;background:{color}"></span></span>'
            f'<span class="val">{value}</span></div>')


def rel(path: Path) -> str:
    """Path relative to OUTPUT_DIR for use as an <img src>."""
    try:
        return path.relative_to(config.OUTPUT_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    banner("Building HTML run report")

    dup = read_csv(config.LOG_DIR / "stage1_duplicates.csv")
    qual = read_csv(config.LOG_DIR / "stage2_quality.csv")
    faces = read_csv(config.LOG_DIR / "stage2b_faces.csv")
    work = read_csv(config.LOG_DIR / "selection_worksheet.csv")
    final = read_csv(config.LOG_DIR / "final_selection.csv")

    n_dup = sum(1 for r in dup if r.get("decision", "").startswith("moved"))
    n_blur = count_files(config.BLUR_DIR)
    n_exp = count_files(config.EXPOSURE_DIR)
    n_junk = count_files(config.JUNK_DIR)
    n_survivors = len(work) or count_files(config.WORKING_DIR)
    n_original = n_survivors + n_dup + n_blur + n_exp + n_junk
    n_blink = sum(1 for r in faces if r.get("faces", "0") not in ("0", "")
                  and float(r.get("eyes_open", 1)) < 1.0)
    n_group = sum(1 for r in faces
                  if int(r.get("faces", 0) or 0) >= config.GROUP_PROTECT_MIN_FACES)

    cat_counts = Counter(r["category"] for r in work)
    sel_counts = Counter(r["category"] for r in final)

    # Selection preview montage (best ~64 by album_score).
    preview_img = config.CONTACT_DIR / "selection_preview.jpg"
    top = sorted(work, key=lambda r: float(r.get("album_score", 0)), reverse=True)
    top_paths = [Path(r["source_path"]) for r in top
                 if r["file"] in {f["file"] for f in final}][:64]
    have_preview = montage(top_paths, preview_img)

    funnel = "".join([
        bar(f"Originals (estimated)", n_original, n_original, "#90a4ae"),
        bar("− junk / non-camera", n_junk, n_original, "#bdbdbd"),
        bar("− burst / duplicates", n_dup, n_original, "#ef5350"),
        bar("− blurry", n_blur, n_original, "#ff7043"),
        bar("− bad exposure", n_exp, n_original, "#ffa726"),
        bar("Survivors → scored", n_survivors, n_original, "#66bb6a"),
        bar("Auto-selected album", len(final), n_original or 1, "#7c4dff"),
    ])
    cat_bars = "".join(
        bar(c, cat_counts.get(c, 0), max(cat_counts.values()) if cat_counts else 1)
        for c in config.SCENE_CATEGORIES)
    sel_bars = "".join(
        bar(c, sel_counts.get(c, 0), max(sel_counts.values()) if sel_counts else 1, "#7c4dff")
        for c in config.SCENE_CATEGORIES)

    def sheet_block(title, img: Path, note):
        if not img.exists():
            return ""
        return (f"<h3>{html.escape(title)}</h3><p class='note'>{html.escape(note)}</p>"
                f"<img class='sheet' src='{rel(img)}'>")

    htmls = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Wedding Photo Sorter — Run Report</title>
<style>
 body{{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:24px auto;
   padding:0 18px;color:#222;line-height:1.5}}
 h1{{margin-bottom:0}} .sub{{color:#888;margin-top:4px}}
 h2{{margin-top:38px;border-bottom:2px solid #eee;padding-bottom:6px}}
 .row{{display:flex;align-items:center;margin:4px 0}}
 .lbl{{width:230px;font-size:14px}} .val{{width:60px;text-align:right;font-variant-numeric:tabular-nums}}
 .bar{{flex:1;background:#f0f0f0;border-radius:6px;height:16px;overflow:hidden;margin:0 10px}}
 .bar>span{{display:block;height:100%}}
 .note{{color:#888;font-size:13px;margin:2px 0 8px}}
 img.sheet{{max-width:100%;border:1px solid #ddd;border-radius:8px;margin:6px 0 20px}}
 .cards{{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0}}
 .card{{background:#faf8ff;border:1px solid #ede7ff;border-radius:10px;padding:14px 18px;min-width:130px}}
 .card b{{font-size:26px;display:block}} .card span{{color:#888;font-size:13px}}
</style></head><body>
<h1>Wedding Photo Sorter</h1>
<p class="sub">Run report · working folder: {html.escape(str(config.WORKING_DIR))}</p>

<div class="cards">
 <div class="card"><b>{n_original}</b><span>originals (est.)</span></div>
 <div class="card"><b>{n_survivors}</b><span>survivors scored</span></div>
 <div class="card"><b>{len(final)}</b><span>auto-selected</span></div>
 <div class="card"><b>{n_blink}</b><span>blink-flagged</span></div>
 <div class="card"><b>{n_group}</b><span>group shots kept</span></div>
</div>

<h2>The funnel</h2>{funnel}

<h2>What got cut</h2>
{sheet_block("Rejected — blurry", config.CONTACT_DIR / "rejected_blurry.jpg",
             "Below the sharpness threshold. Rescue any keepers from _rejects/blurry.")}
{sheet_block("Rejected — exposure", config.CONTACT_DIR / "rejected_exposure.jpg",
             "Too much crushed-black or blown-white. Originals in _rejects/exposure.")}

<h2>Scene breakdown (all survivors)</h2>{cat_bars}

<h2>Auto-selected album per category</h2>{sel_bars}

<h2>Selection preview</h2>
{"<p class='note'>Top picks by album score.</p><img class='sheet' src='" + rel(preview_img) + "'>" if have_preview else "<p class='note'>Run 05_select.py to generate the album preview.</p>"}

<p class="sub" style="margin-top:40px">Generated by report.py · refine the final pick in digiKam.</p>
</body></html>"""

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_PATH.write_text(htmls, encoding="utf-8")
    print(f"Report written: {config.REPORT_PATH}")
    print("Open it in your browser.")


if __name__ == "__main__":
    main()
