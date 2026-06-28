"""
Local review GUI -- click-to-keep/reject in your browser (no upload, all local).

A lightweight Gradio app to make the final taste call without learning digiKam:
  * pick an event + scene category,
  * browse the ranked photos (best first), each captioned with its score and
    current KEEP/CUT state (and any VIP tags),
  * click a photo to toggle keep/cut,
  * Save -> writes _logs/picks.csv and a "Pick" XMP sidecar next to each kept
    original (so digiKam/Lightroom agree with your choices too).

Defaults to whatever Stage 5 already selected, so you start from the draft.

Run:  python review_app.py     (then open the printed http://127.0.0.1 URL)
"""
import csv
from pathlib import Path

import gradio as gr

import config
from common import banner


def load_rows():
    ws = config.LOG_DIR / "selection_worksheet.csv"
    if not ws.exists():
        raise SystemExit("No worksheet -- run 04_group.py (and 05_select.py) first.")
    rows = list(csv.DictReader(open(ws, encoding="utf-8")))
    for r in rows:
        r["album_score"] = float(r["album_score"])
    return rows


def initial_keep(rows):
    fs = config.LOG_DIR / "final_selection.csv"
    picks = ({r["file"] for r in csv.DictReader(open(fs, encoding="utf-8"))}
             if fs.exists() else set())
    return {r["file"]: (r["file"] in picks) for r in rows}


def stars_for(score: float) -> int:
    for threshold, stars in config.STAR_THRESHOLDS:
        if score >= threshold:
            return stars
    return 1


def write_pick_xmp(row):
    src = Path(row["source_path"])
    if not src.exists():
        return
    kws = [f"event:{row.get('event','all')}", f"scene:{row['category']}", "Pick"]
    kws += [f"VIP:{v}" for v in row.get("vips", "").split("|") if v]
    bag = "".join(f"<rdf:li>{k}</rdf:li>" for k in kws)
    xmp = (f'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
           f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
           f'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           f'<rdf:Description rdf:about="" '
           f'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
           f'xmlns:dc="http://purl.org/dc/elements/1.1/" '
           f'xmp:Rating="{stars_for(row["album_score"])}" '
           f'xmp:Label="{row["category"]}">'
           f'<dc:subject><rdf:Bag>{bag}</rdf:Bag></dc:subject>'
           f'</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>')
    src.with_suffix(src.suffix + ".xmp").write_text(xmp, encoding="utf-8")


def build():
    rows = load_rows()
    events = sorted({r.get("event", "all") for r in rows})
    cats = sorted({r["category"] for r in rows})

    def filtered(event, cat):
        sel = [r for r in rows if r.get("event", "all") == event and r["category"] == cat]
        return sorted(sel, key=lambda r: r["album_score"], reverse=True)

    def render(event, cat, keep):
        items = []
        for r in filtered(event, cat):
            mark = "✓ KEEP" if keep.get(r["file"]) else "✗ cut"
            vip = (" · " + r["vips"].replace("|", ", ")) if r.get("vips") else ""
            cap = f"{mark}  ·  s{r['album_score']:.1f}{vip}  ·  {r['file']}"
            items.append((r["source_path"], cap))
        kept = sum(1 for r in filtered(event, cat) if keep.get(r["file"]))
        return items, f"{kept} kept / {len(items)} in {event}/{cat}"

    with gr.Blocks(title="Wedding Photo Review") as app:
        gr.Markdown("## Wedding Photo Review — click a photo to toggle KEEP / cut")
        keep_state = gr.State(initial_keep(rows))
        with gr.Row():
            ev = gr.Dropdown(events, value=events[0], label="Event")
            cat = gr.Dropdown(cats, value=cats[0], label="Category")
            status = gr.Markdown()
        gallery = gr.Gallery(label="Ranked best-first", columns=5, height=620,
                             allow_preview=True)
        with gr.Row():
            save_btn = gr.Button("💾 Save picks + write XMP", variant="primary")
            save_msg = gr.Markdown()

        def refresh(event, category, keep):
            items, stat = render(event, category, keep)
            return items, stat

        def on_select(event, category, keep, evt: gr.SelectData):
            flist = filtered(event, category)
            if 0 <= evt.index < len(flist):
                f = flist[evt.index]["file"]
                keep[f] = not keep.get(f, False)
            items, stat = render(event, category, keep)
            return items, stat, keep

        def save(keep):
            out = [{"file": r["file"], "event": r.get("event", "all"),
                    "category": r["category"], "album_score": r["album_score"],
                    "keep": bool(keep.get(r["file"]))} for r in rows]
            path = config.LOG_DIR / "picks.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["file", "event", "category",
                                                   "album_score", "keep"])
                w.writeheader(); w.writerows(out)
            n = 0
            for r in rows:
                if keep.get(r["file"]):
                    write_pick_xmp(r); n += 1
            return f"Saved {n} keeps to {path} and wrote {n} XMP sidecars."

        ev.change(refresh, [ev, cat, keep_state], [gallery, status])
        cat.change(refresh, [ev, cat, keep_state], [gallery, status])
        gallery.select(on_select, [ev, cat, keep_state], [gallery, status, keep_state])
        save_btn.click(save, keep_state, save_msg)
        app.load(refresh, [ev, cat, keep_state], [gallery, status])
    return app


if __name__ == "__main__":
    banner("Launching local review GUI (Gradio)")
    build().launch(inbrowser=True)
