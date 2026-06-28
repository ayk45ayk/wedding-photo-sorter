"""
XMP sidecar export -- so digiKam / Lightroom inherit the pipeline's work.

Writes a `<photo>.xmp` next to each ORIGINAL photo in WORKING_DIR containing:
  * Rating  (1-5 stars, mapped from album_score via config.STAR_THRESHOLDS)
  * Label   (the scene category)
  * Keywords: event:<name>, VIP:<name>, and "Pick" for selected photos

Then point digiKam/Lightroom at WORKING_DIR and filter by stars/label/keyword --
e.g. show only 4-5 star "Pick" photos to land on the curated set, with full
freedom to promote/demote by hand. Nothing in your images is modified; sidecars
are separate files you can delete any time.

Config: XMP_WRITE_FOR = "selection" (picks only) or "all" (every survivor).

Run:  python export_xmp.py   (after 04_group.py, ideally after 05_select.py)
"""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

import config
from common import banner

XMP_TEMPLATE = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
   xmlns:xmp="http://ns.adobe.com/xap/1.0/"
   xmlns:dc="http://purl.org/dc/elements/1.1/"
   xmp:Rating="{rating}"
   xmp:Label="{label}">
   <dc:subject>
    <rdf:Bag>
{keywords}
    </rdf:Bag>
   </dc:subject>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def stars_for(score: float) -> int:
    for threshold, stars in config.STAR_THRESHOLDS:
        if score >= threshold:
            return stars
    return 1


def main() -> None:
    banner("XMP sidecar export")
    ws = config.LOG_DIR / "selection_worksheet.csv"
    if not ws.exists():
        raise SystemExit("No worksheet -- run 04_group.py first.")
    rows = list(csv.DictReader(open(ws, encoding="utf-8")))

    picks = set()
    fs = config.LOG_DIR / "final_selection.csv"
    if fs.exists():
        picks = {r["file"] for r in csv.DictReader(open(fs, encoding="utf-8"))}
    elif config.XMP_WRITE_FOR == "selection":
        print("  (no final_selection.csv -- run 05_select.py, or set "
              "XMP_WRITE_FOR='all'); writing for all survivors instead.")

    written = 0
    for r in rows:
        is_pick = r["file"] in picks
        if config.XMP_WRITE_FOR == "selection" and picks and not is_pick:
            continue
        src = Path(r["source_path"])
        if not src.exists():
            continue

        kws = [f"event:{r.get('event', 'all')}", f"scene:{r['category']}"]
        kws += [f"VIP:{v}" for v in r.get("vips", "").split("|") if v]
        if is_pick:
            kws.append("Pick")
        kw_xml = "\n".join(f"     <rdf:li>{escape(k)}</rdf:li>" for k in kws)

        xmp = XMP_TEMPLATE.format(
            rating=stars_for(float(r["album_score"])),
            label=escape(r["category"]),
            keywords=kw_xml)
        src.with_suffix(src.suffix + ".xmp").write_text(xmp, encoding="utf-8")
        written += 1

    scope = "selected picks" if (picks and config.XMP_WRITE_FOR == "selection") else "all survivors"
    print(f"\nWrote {written} .xmp sidecars ({scope}) next to the originals in "
          f"{config.WORKING_DIR}.")
    print("In digiKam: point a collection at that folder, then filter by "
          "Rating / Label / the 'Pick' tag.")


if __name__ == "__main__":
    main()
