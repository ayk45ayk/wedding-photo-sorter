"""
Central configuration for the wedding photo sorter.
Edit the paths and (optionally) the thresholds, then run the stages in order.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# PATHS  --  edit these two lines
# ---------------------------------------------------------------------------
# A *copy* of your photos. The pipeline moves rejects OUT of this folder,
# so it always contains the current survivors. NEVER point this at originals.
WORKING_DIR = Path(r"C:\Users\nimis\OneDrive\Desktop\Aayush and Nimisha-15a5c")

# Dry-run / smoke-test cap: process only this many photos per stage (sampled
# EVENLY across the timeline so all events are represented). None = all photos.
# Override per run without editing this file:  python 03_embed_score.py --limit 200
SAMPLE_LIMIT = None

# Parallelism for the CPU-bound stages (01 dedupe, 02 quality, 02b faces).
# 0 = auto (use all logical cores). Set to 1 to force the old single-process
# behavior, or lower it (e.g. 4) if the machine becomes unresponsive or RAM
# runs tight during the faces stage.
WORKERS = 0

# Where everything the pipeline produces goes (rejects, grouped output, logs).
OUTPUT_DIR  = Path(r"C:\Users\nimis\OneDrive\Desktop\Wedding Photo output")

# ---------------------------------------------------------------------------
# Derived paths (no need to edit)
# ---------------------------------------------------------------------------
REJECTS_DIR   = OUTPUT_DIR / "_rejects"
DUP_DIR       = REJECTS_DIR / "duplicates"
BLUR_DIR      = REJECTS_DIR / "blurry"
EXPOSURE_DIR  = REJECTS_DIR / "exposure"
CONTACT_DIR   = OUTPUT_DIR / "_contact_sheets"
GROUPED_DIR   = OUTPUT_DIR / "grouped"
SELECTION_DIR = OUTPUT_DIR / "selection"      # auto-proposed final picks (Stage 5)
CACHE_DIR     = OUTPUT_DIR / "_cache"
LOG_DIR       = OUTPUT_DIR / "_logs"
REPORT_PATH   = OUTPUT_DIR / "report.html"
JUNK_DIR      = REJECTS_DIR / "junk"          # screenshots / non-camera images
PROXY_NOTE    = "RAW-only files get a .jpg proxy written INTO WORKING_DIR; the real RAW is carried via raw_map.json"

# ---------------------------------------------------------------------------
# Stage 1 -- near-duplicate / burst removal
# ---------------------------------------------------------------------------
PHASH_SIZE       = 8     # perceptual hash size (8 -> 64-bit hash)
PHASH_THRESHOLD  = 14     # max Hamming distance to treat two frames as "the same shot"
BURST_GAP_SEC    = 30     # only cluster as a burst if shots are within this many seconds
# Of each near-duplicate group, keep the top-K frames (rest are duplicates).
DEDUP_KEEP_PER_BURST = 2
# Where/how duplicate removal happens:
#   True  -> SKIP the upfront cut; score everything, then 03c_dedupe.py removes
#            duplicates by (embedding similarity + capture time + album_score),
#            keeping the best-LOOKING frame. Best quality; ideal when duplicates
#            are a modest share. (Recommended.)
#   False -> Stage 1 (01_dedupe.py) removes all but the K SHARPEST up front,
#            before scoring (cheaper GPU work, but keeper = sharpest, not best
#            expression). Prefer only if a LARGE share of photos are bursts.
DEDUP_AFTER_SCORING = True
# Post-scoring dedup (03c, when DEDUP_AFTER_SCORING=True): two frames are "the
# same moment" if their CLIP embeddings are at least this cosine-similar AND were
# shot within DEDUP_TIME_SEC seconds of each other.
DEDUP_SIM_THRESHOLD = 0.94
DEDUP_TIME_SEC      = 10

# ---------------------------------------------------------------------------
# Stage 2 -- technical quality cull  (conservative on purpose)
# ---------------------------------------------------------------------------
BLUR_THRESHOLD       = 60.0   # Laplacian variance below this = likely blurry
EXPOSURE_CLIP_FRAC   = 0.55   # >55% of pixels crushed to black or blown white = bad exposure
RESIZE_FOR_ANALYSIS  = 1024   # longest edge (px) used for blur/exposure math (speed)

# ---------------------------------------------------------------------------
# Stage 3 -- CLIP embeddings + aesthetic score
# ---------------------------------------------------------------------------
CLIP_MODEL      = "ViT-L-14"
CLIP_PRETRAINED = "openai"
CLIP_BATCH_SIZE = 8          # lower to 4 if you hit CUDA out-of-memory on a 4GB 3050
# LAION aesthetic predictor head (auto-downloaded on first run):
AESTHETIC_URL   = "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth"

# ---------------------------------------------------------------------------
# Stage 4 -- scene grouping (zero-shot categories)
# Tweak this list to match the album story you want to tell.
# ---------------------------------------------------------------------------
SCENE_CATEGORIES = {
    "ceremony":        "the wedding ceremony, vows, exchanging rings at the altar or mandap",
    "couple_portrait": "a romantic portrait of just the bride and groom together",
    "family_group":    "a posed group photo of family members and guests",
    "rings_details":   "close-up detail shot of wedding rings, jewelry, shoes, invitation or decor objects",
    "reception_dance": "people dancing and celebrating at the reception party",
    "venue_decor":     "the decorated venue, flowers, stage, table settings, lighting",
    "candid":          "a candid emotional moment, laughing, crying, hugging",
    "food_cake":       "food, the wedding cake, drinks, or the cake cutting",
}

# ---------------------------------------------------------------------------
# Stage 2b -- faces / eyes-closed / smile  (MediaPipe FaceLandmarker, CPU)
# ---------------------------------------------------------------------------
FACE_RESIZE        = 1600   # longest edge for landmark detection (group shots need detail)
FACE_MAX           = 12     # max faces to detect per photo
BLINK_THRESHOLD    = 0.50   # blendshape eyeBlink score above this = that eye is closed
FACE_LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                       "face_landmarker/float16/1/face_landmarker.task")

# ---------------------------------------------------------------------------
# Combined "album score" weights (used in Stage 4 ranking & Stage 5 selection)
#   album_score = aesthetic + SMILE_BONUS*smile - BLINK_PENALTY*(faces blinking)
# ---------------------------------------------------------------------------
SMILE_BONUS    = 0.7    # max bump for a genuine smile
BLINK_PENALTY  = 2.5    # penalty when eyes are closed (scaled by fraction of faces blinking)

# ---------------------------------------------------------------------------
# Stage 4 -- within-scene near-twin clustering
# ---------------------------------------------------------------------------
SCENE_SIM_THRESHOLD = 0.92   # cosine sim above which two shots are "near twins"
MAX_PER_CLUSTER     = 2      # keep at most this many near-twins per scene cluster

# ---------------------------------------------------------------------------
# Stage 5 -- auto final selection
# ---------------------------------------------------------------------------
TARGET_COUNT = 450     # aim for this many; stays within [TARGET_MIN, TARGET_MAX]
TARGET_MIN   = 300
TARGET_MAX   = 600
GROUP_PROTECT_MIN_FACES = 5   # photos with >= this many faces are always kept
# Relative share of the album per category (auto-normalized; tweak to taste):
CATEGORY_WEIGHTS = {
    "ceremony":        1.5,
    "couple_portrait": 2.0,
    "family_group":    1.5,
    "rings_details":   0.7,
    "reception_dance": 1.3,
    "venue_decor":     0.7,
    "candid":          1.5,
    "food_cake":       0.6,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff"}

# ---------------------------------------------------------------------------
# Stage 0 -- ingest: RAW pairing, junk filter, event detection
# ---------------------------------------------------------------------------
RAW_EXTS = {".cr2", ".cr3", ".nef", ".arw", ".raf", ".rw2", ".orf", ".dng",
            ".pef", ".srw", ".raw"}
# Junk filter (screenshots / WhatsApp / non-camera). A file is junk if it has
# NO camera EXIF (make/model) AND (is small OR a screenshot-ish aspect ratio).
JUNK_MIN_LONG_EDGE = 1000     # real camera photos are bigger than this
JUNK_REQUIRE_EXIF  = True     # treat "no camera make/model" as a junk signal
# Event detection: a time gap larger than this starts a new event.
EVENT_GAP_MINUTES  = 90
# Optional manual names, in chronological order (else auto "event_1", "event_2"...):
EVENT_NAMES = []   # e.g. ["mehendi", "haldi", "sangeet", "ceremony", "reception"]

# ---------------------------------------------------------------------------
# Stage 3b -- face recognition + VIP boosting  (InsightFace, GPU)
# ---------------------------------------------------------------------------
INSIGHTFACE_MODEL = "buffalo_l"   # 'buffalo_s' is lighter if VRAM is tight
FACE_DET_SIZE     = 640
# Parallel GPU workers for face detection. 2 fits a 4 GB card (~1.4 GB each)
# and fills the GPU's idle gaps. Raise only if you have more VRAM; set 1 to
# disable (single stream). On out-of-memory it auto-falls back to 1.
RECOGNIZE_GPU_WORKERS = 2
IDENTITY_SIM      = 0.35   # cosine sim above which two faces are the same person
# Drop a few clear reference photos of each key person into VIP_DIR, one
# SUBFOLDER per person (e.g. vip/Bride/*.jpg, vip/Groom/*.jpg).
VIP_DIR    = WORKING_DIR.parent / "vip"
VIP_BONUS  = 1.0     # album_score bump for a photo containing any VIP
MIN_PER_VIP = 8      # selection guarantees at least this many shots of each VIP

# ---------------------------------------------------------------------------
# XMP sidecar export -- album_score -> star rating
# ---------------------------------------------------------------------------
STAR_THRESHOLDS = [(7.5, 5), (6.5, 4), (5.5, 3), (4.5, 2)]   # else 1 star
XMP_WRITE_FOR   = "selection"   # "selection" (picks only) or "all" (every survivor)
