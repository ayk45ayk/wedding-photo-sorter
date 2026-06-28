"""
Stage 2 -- Technical quality cull (blur + bad exposure).

Conservative by design: it only flags clearly bad frames and builds a contact
sheet of everything it moved so you can rescue any mistakes in seconds.

Run:  python 02_quality.py
Then open the contact sheets in _contact_sheets/ and drag anything good back
into the working folder before moving on.
"""
from pathlib import Path

from PIL import Image

import config
from common import (banner, init_cpu, load_rgb, parallel_map, quality_worker,
                    safe_move, working_images, write_csv)


def build_contact_sheet(paths, out_path, cols=6, thumb=220):
    """Tile thumbnails into one big JPEG for quick visual review."""
    if not paths:
        return
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (20, 20, 20))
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
    print(f"  contact sheet: {out_path}")


def main() -> None:
    banner("STAGE 2  -  technical quality cull")
    images = working_images()
    print(f"Analysing {len(images)} survivors")

    rows, blurred, exposed = [], [], []
    for r in parallel_map(quality_worker, [str(p) for p in images], "quality",
                          initializer=init_cpu):
        if not r:
            continue
        p, sharp, clip = Path(r["path"]), r["sharp"], r["clip"]
        verdict = "keep"
        if sharp < config.BLUR_THRESHOLD:
            verdict = "blurry"
            blurred.append(p)
        elif clip > config.EXPOSURE_CLIP_FRAC:
            verdict = "exposure"
            exposed.append(p)
        rows.append({"file": p.name, "sharpness": round(sharp, 1),
                     "clipped_frac": round(clip, 3), "verdict": verdict})

    for p in blurred:
        safe_move(p, config.BLUR_DIR)
    for p in exposed:
        safe_move(p, config.EXPOSURE_DIR)

    write_csv(config.LOG_DIR / "stage2_quality.csv", rows,
              ["file", "sharpness", "clipped_frac", "verdict"])
    build_contact_sheet([config.BLUR_DIR / p.name for p in blurred],
                         config.CONTACT_DIR / "rejected_blurry.jpg")
    build_contact_sheet([config.EXPOSURE_DIR / p.name for p in exposed],
                         config.CONTACT_DIR / "rejected_exposure.jpg")

    print(f"\nMoved {len(blurred)} blurry and {len(exposed)} bad-exposure frames.")
    print(f"Survivors remaining: {len(images) - len(blurred) - len(exposed)}")
    print("REVIEW the contact sheets and drag any good shots back into the "
          "working folder before Stage 3.")
    print(f"Log: {config.LOG_DIR / 'stage2_quality.csv'}")


if __name__ == "__main__":
    main()
