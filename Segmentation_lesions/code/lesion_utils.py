"""Loading, ground-truth lesion mask, segmentation and lesion-specific metrics."""
import json
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

import config as C
from src import utils                      # parent project: noise, metrics, Canny edges

ST6 = ndi.generate_binary_structure(3, 1)
ST26 = np.ones((3, 3, 3))
ST8 = np.ones((3, 3))


# ---------------------------------------------------------------- data
_scale = {}


def clean_scale():
    """Same normalisation as before: divide by the clean-volume maximum."""
    if "s" not in _scale:
        _scale["s"] = float(np.asarray(nib.load(C.DATA_DIR / "brainweb_msl_0.mnc.gz").dataobj).max())
    return _scale["s"]


def load_volume(level):
    d = np.asarray(nib.load(C.DATA_DIR / f"brainweb_msl_{level}.mnc.gz").dataobj)
    return d / clean_scale()


# ---------------------------------------------------------------- ground truth
def load_labels():
    """BrainWeb discrete anatomical model of the moderate-MS phantom (labels 0-10, 10 = MS lesion)."""
    return np.rint(np.asarray(nib.load(C.DATA_DIR / C.LABEL_FILE).dataobj)).astype(np.uint8)


def ground_truth(labels):
    """Lesion mask and the regions used by the metrics, all from the label volume (noise independent).

    mask      label == 10
    zone      white matter + lesion: where the fixed threshold is applied (false alarms inside WM count)
    zone_near lesions dilated by ZONE_DILATE, CSF removed (a more forgiving, lesion-neighbourhood Dice)
    tissue    grey + white matter, where lesion surround rings are taken from
    """
    mask = labels == C.LESION_LABEL
    zone = (labels == 3) | mask
    zone_near = ndi.binary_dilation(mask, ST6, iterations=C.ZONE_DILATE) & (labels != 1)
    tissue = (labels == 2) | (labels == 3)
    return dict(mask=mask, zone=zone, zone_near=zone_near, tissue=tissue)


def choose_threshold(clean, gt):
    """ONE threshold, chosen on the clean volume only: maximises Dice(clean > T inside zone, mask)."""
    grid = np.arange(0.30, 0.80, 0.005)
    d = [dice((clean > t) & gt["zone"], gt["mask"]) for t in grid]
    return float(grid[int(np.argmax(d))]), float(max(d))


def threshold():
    return json.load(open(C.RESULTS / "threshold.json"))["T"]


def segment(u, zone2d):
    """The one fixed segmentation: u > T (T chosen once on the clean volume), restricted to a zone."""
    return (u > threshold()) & zone2d


# ---------------------------------------------------------------- slice selection
def select_slices(mask3d):
    cnt = mask3d.sum((1, 2))
    order = np.argsort(cnt)[::-1]
    big = []
    for k in order:
        if cnt[k] == 0:
            break
        if all(abs(int(k) - b) >= C.MIN_SLICE_GAP for b in big):
            big.append(int(k))
        if len(big) == C.N_LARGE:
            break
    nz = np.where((cnt >= 8) & (cnt <= 3 * C.SMALL_TARGET))[0]
    nz = [int(k) for k in nz if all(abs(int(k) - b) >= C.MIN_SLICE_GAP for b in big)]
    small = min(nz, key=lambda k: abs(cnt[k] - C.SMALL_TARGET)) if nz else None
    return big, small, cnt


# ---------------------------------------------------------------- lesion metrics
def boundary(mask):
    return mask & ~ndi.binary_erosion(mask, ST8[:, :])


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def lesion_list(mask2d):
    lab, n = ndi.label(mask2d, ST8)
    return lab, n


def size_bin(area):
    for i, (lo, hi) in enumerate(C.SIZE_BINS):
        if lo <= area <= hi:
            return C.SIZE_LABELS[i]


def ring_of(les, mask2d, valid):
    """Surround of one lesion: dilation ring RING_IN..RING_OUT, outside all lesions, inside grey / white matter."""
    ring = ndi.binary_dilation(les, ST8, iterations=C.RING_OUT) & ~ndi.binary_dilation(les, ST8, iterations=C.RING_IN)
    return ring & ~ndi.binary_dilation(mask2d, ST8, iterations=1) & valid


def slice_metrics(u, ref, mask2d, zone2d, zone_near2d, tissue2d):
    """Whole-slice and lesion metrics of one restored slice. Returns (slice_row, lesion_rows)."""
    row = dict(MSE=utils.mse(ref, u), PSNR=utils.psnr(ref, u), SSIM=utils.ssim(ref, u))

    seg = segment(u, zone2d)
    row["Dice"] = dice(seg, mask2d)                                  # zone = WM + lesion
    row["Dice_near"] = dice(segment(u, zone_near2d), mask2d)         # zone = lesion neighbourhood

    bs, bm = boundary(seg), boundary(mask2d)
    row["boundary_F1"] = utils.boundary_f1(bs, bm)
    row["displacement"] = float(ndi.distance_transform_edt(~bm)[bs].mean()) if bs.any() else float("nan")

    near = ndi.binary_dilation(mask2d, ST8, iterations=C.EDGE_ZONE)
    e_pred, e_ref = utils.edges(u) & near, utils.edges(ref) & near
    row["canny_F1"] = utils.boundary_f1(e_pred, e_ref)
    row["canny_chamfer"] = utils.chamfer(e_pred, e_ref)

    lab, n = lesion_list(mask2d)
    valid = tissue2d
    rows = []
    for i in range(1, n + 1):
        les = lab == i
        ring = ring_of(les, mask2d, valid)
        area = int(les.sum())
        r = np.nan
        if ring.sum() >= 4:
            den = ref[les].mean() - ref[ring].mean()
            if den > C.MIN_CONTRAST:
                r = (u[les].mean() - u[ring].mean()) / den
        rows.append(dict(lesion=i, area=area, size_bin=size_bin(area), R=r,
                         covered=float(seg[les].mean()), detected=bool(seg[les].mean() >= C.DETECT_FRAC)))
    row["R"] = float(np.nanmean([x["R"] for x in rows])) if rows else np.nan
    row["detect_rate"] = float(np.mean([x["detected"] for x in rows])) if rows else np.nan
    row["n_lesions"] = n
    return row, rows
