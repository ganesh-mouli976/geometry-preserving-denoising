"""Single config for the MS-lesion experiment. Everything else reads from here."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # Segmentation_lesions/
PARENT = ROOT.parent                    # healthy-brain project (src/ is imported from here)
sys.path.insert(0, str(PARENT))

DATA_DIR = ROOT
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

SEED = 0
NOISE_LEVELS = [1, 3, 7, 9]             # BrainWeb noise %, 0 is the clean reference

# ---- slice selection
N_LARGE = 3                             # slices with the largest lesion load
MIN_SLICE_GAP = 5                       # ...at least this many slices apart
SMALL_TARGET = 20                       # one extra slice with ~this many lesion pixels

# ---- proxy lesion mask (no ground-truth labels were supplied), normalised units
WM_LEVEL = 1385 / 5271.5                # white matter plateau read from the clean histogram
WM_TOL = 80 / 5271.5
T_LO = 2200 / 5271.5                    # lesion threshold, chosen once on the clean 0% volume
T_HI = 4300 / 5271.5                    # above this is CSF
CSF_CORE = 4450 / 5271.5                # CSF core, lesions within CSF_MARGIN voxels of it are not used
CSF_MARGIN = 3
WM_FRAC_THR = 0.45                      # local white-matter fraction needed around a lesion
WM_FRAC_SIZE = 13
MIN_LESION_VOX = 8
ZONE_DILATE = 3                         # lesion-bearing zone = mask dilated by this many voxels

# ---- lesion metrics
DETECT_FRAC = 0.5                       # lesion detected if >= this fraction of its pixels is segmented
SIZE_BINS = [(1, 9), (10, 29), (30, 10 ** 6)]    # lesion area in pixels
SIZE_LABELS = ["small (<10 px)", "medium (10-29 px)", "large (>=30 px)"]
RING_IN, RING_OUT = 1, 3                # surround ring: between these dilation radii
EDGE_ZONE = 4                           # Canny edges are compared within this distance of a lesion

# ---- denoising protocol (identical to the healthy-brain notebooks 05 / 07)
TV_ITERS = 400
TGV_ITERS = 800
BG_THRESH = 0.01                        # background (air) in the clean slice, for sigma estimation

# ---- sensitivity sweeps
SWEEP_TV_C = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]            # lambda = c * sigma
SWEEP_TGV_C = [0.5, 1, 2, 4]                                     # alpha1 = c * sigma
SWEEP_TGV_RATIO = [0.1, 0.25, 0.5, 1, 2, 4]                      # alpha0 / alpha1
SWEEP_TGV_LEVELS = [3, 9]
