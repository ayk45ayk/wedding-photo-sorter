"""
Orchestrator -- run the whole pipeline end-to-end with one command.

Runs each stage in order, in its own process (so the digit-named scripts and
their heavy imports stay isolated), stops on the first failure, and tells you
exactly how to resume.

Examples
--------
  python run_all.py                 # full pipeline on all photos
  python run_all.py --limit 200     # quick dry run on an evenly-spaced sample
  python run_all.py --from embed     # resume starting at the CLIP stage
  python run_all.py --skip recognize # skip face recognition this time
  python run_all.py --no-optional    # skip optional stages (recognize, xmp)
  python run_all.py --pause          # pause after the quality cull for manual review
  python run_all.py --plan           # just print what would run, don't run it

Stage ids: ingest dedupe quality faces recognize embed group select xmp report
(The interactive review GUI, review_app.py, is intentionally NOT part of this.)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import config

HERE = Path(__file__).parent

# id -> (script, optional?, accepts --limit?)
STAGES = [
    ("ingest",       "00_ingest.py",      False, False),
    ("dedupe",       "01_dedupe.py",      False, True),   # sharpness-first (DEDUP_AFTER_SCORING=False)
    ("quality",      "02_quality.py",     False, True),
    ("faces",        "02b_faces.py",      False, True),
    ("recognize",    "03b_recognize.py",  True,  True),
    ("embed",        "03_embed_score.py", False, True),
    ("dedupe_score", "03c_dedupe.py",     False, False),  # score-aware (DEDUP_AFTER_SCORING=True)
    ("group",        "04_group.py",       False, False),
    ("select",       "05_select.py",      False, False),
    ("xmp",          "export_xmp.py",     True,  False),
    ("report",       "report.py",         False, False),
]
IDS = [s[0] for s in STAGES]


def parse_args():
    p = argparse.ArgumentParser(description="Run the wedding photo sorter pipeline.")
    p.add_argument("--limit", type=int, help="cap photos per stage (evenly sampled)")
    p.add_argument("--from", dest="from_stage", choices=IDS, help="start at this stage")
    p.add_argument("--only", nargs="+", choices=IDS, help="run only these stages")
    p.add_argument("--skip", nargs="+", choices=IDS, default=[], help="skip these stages")
    p.add_argument("--no-optional", action="store_true", help="skip optional stages")
    p.add_argument("--pause", action="store_true",
                   help="pause after 'quality' so you can rescue good shots")
    p.add_argument("--plan", action="store_true", help="print the plan and exit")
    return p.parse_args()


def build_plan(args):
    # Pick the dedup stage that matches the configured mode, drop the other.
    after = getattr(config, "DEDUP_AFTER_SCORING", False)
    unused = "dedupe" if after else "dedupe_score"
    stages = [s for s in STAGES if s[0] != unused]
    if args.only:
        stages = [s for s in stages if s[0] in args.only]
    if args.from_stage:
        start = IDS.index(args.from_stage)
        stages = [s for s in stages if IDS.index(s[0]) >= start]
    if args.no_optional:
        stages = [s for s in stages if not s[2]]
    stages = [s for s in stages if s[0] not in args.skip]
    return stages


def main():
    args = parse_args()
    plan = build_plan(args)

    print("=" * 70)
    print("  Wedding Photo Sorter -- pipeline run")
    print("=" * 70)
    print("Plan:", " -> ".join(s[0] for s in plan) or "(nothing)")
    if args.limit:
        print(f"Sample limit: {args.limit} photos per per-photo stage")
    if args.plan or not plan:
        return 0

    overall = time.perf_counter()
    for sid, script, optional, takes_limit in plan:
        path = HERE / script
        if not path.exists():
            print(f"\n!! {script} not found -- skipping {sid}")
            continue
        cmd = [sys.executable, str(path)]
        if args.limit and takes_limit:
            cmd += ["--limit", str(args.limit)]

        print(f"\n{'-'*70}\n>> STAGE: {sid}   ({script})\n{'-'*70}")
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=str(HERE))
        dt = time.perf_counter() - t0

        if result.returncode != 0:
            tag = "optional" if optional else "REQUIRED"
            print(f"\n!! Stage '{sid}' ({tag}) failed after {dt:.0f}s "
                  f"(exit {result.returncode}).")
            if optional:
                print("   It's optional -- continuing without it.")
                continue
            print(f"   Fix the error above, then resume with:\n"
                  f"       python run_all.py --from {sid}"
                  + (f" --limit {args.limit}" if args.limit else ""))
            return result.returncode
        print(f"   done in {dt:.0f}s")

        if args.pause and sid == "quality":
            print("\n** PAUSE ** Open OUTPUT_DIR/_contact_sheets, drag any good "
                  "shots back into WORKING_DIR, then press Enter to continue...")
            try:
                input()
            except EOFError:
                pass

    print(f"\n{'='*70}\n  Pipeline complete in {time.perf_counter()-overall:.0f}s.")
    print("  Open OUTPUT_DIR/report.html, then refine in digiKam or run "
          "review_app.py.\n" + "=" * 70)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run run_all.py (stages already done are cached/"
              "resumable) or use --from <stage>.")
        sys.exit(130)
