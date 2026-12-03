"""Loading, proxy lesion mask, segmentation and lesion-specific metrics."""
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


# ---------------------------------------------------------------- proxy mask
def build_proxy_mask(clean):
    """Proxy lesion mask from the clean 0% volume (no ground-truth labels available).

    1. brain = largest eroded component of the head, dilated back (removes scalp / neck)
    2. candidate voxels: T_LO < u < T_HI inside the brain
    3. keep candidates that sit in a white-matter rich neighbourhood (local WM fraction) and are
       at least CSF_MARGIN voxels away from CSF cores (ventricle / sulcal partial volume)
    4. 3D opening removes thin sheets (cortex / CSF partial volume), size filter removes specks
    5. lesion-bearing zone = mask dilated by ZONE_DILATE; the mask is re-thresholded inside it
       so that segment(clean) == mask exactly.
    """
    m = ndi.binary_erosion(clean > 1000 / 5271.5, ST6, iterations=9)
    lab, n = ndi.label(m)
    sz = ndi.sum(m, lab, range(1, n + 1))
    m = lab == (1 + np.argmax(sz))
    brain = ndi.binary_erosion(ndi.binary_dilation(m, ST6, iterations=9), ST6, iterations=3)

    wm = (np.abs(clean - C.WM_LEVEL) < C.WM_TOL).astype(float)
    wf = ndi.uniform_filter(wm, size=C.WM_FRAC_SIZE)
    roi_wide = brain & (wf > C.WM_FRAC_THR)

    # partial-volume rim around CSF has lesion-like intensities, so keep a margin away from CSF cores
    csf_near = ndi.binary_dilation(clean > C.CSF_CORE, ST6, iterations=C.CSF_MARGIN)
    roi_wide = roi_wide & ~csf_near
    cand = (clean > C.T_LO) & (clean < C.T_HI) & roi_wide
    core = ndi.binary_opening(cand, ST6)
    keep = ndi.binary_propagation(core, mask=cand, structure=ST6)
    lab, n = ndi.label(keep, ST26)
    sz = ndi.sum(keep, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sz >= C.MIN_LESION_VOX)[0])

    zone = ndi.binary_dilation(keep, ST6, iterations=C.ZONE_DILATE) & brain
    mask = (clean > C.T_LO) & (clean < C.T_HI) & zone
    return dict(mask=mask, zone=zone, roi_wide=roi_wide, brain=brain)


def segment(u, zone2d):
    """The one fixed segmentation: threshold chosen on the clean image, restricted to the zone."""
    return (u > C.T_LO) & (u < C.T_HI) & zone2d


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
    ring = ndi.binary_dilation(les, ST8, iterations=C.RING_OUT) & ~ndi.binary_dilation(les, ST8, iterations=C.RING_IN)
    return ring & ~ndi.binary_dilation(mask2d, ST8, iterations=1) & valid


def slice_metrics(u, ref, mask2d, zone2d, roi_wide2d, brain2d):
    """Whole-slice and lesion metrics of one restored slice. Returns (slice_row, lesion_rows)."""
    row = dict(MSE=utils.mse(ref, u), PSNR=utils.psnr(ref, u), SSIM=utils.ssim(ref, u))

    seg = segment(u, zone2d)
    row["Dice"] = dice(seg, mask2d)
    seg_wide = (u > C.T_LO) & (u < C.T_HI) & roi_wide2d
    row["Dice_wide"] = dice(seg_wide, mask2d)

    bs, bm = boundary(seg), boundary(mask2d)
    row["boundary_F1"] = utils.boundary_f1(bs, bm)
    row["displacement"] = float(ndi.distance_transform_edt(~bm)[bs].mean()) if bs.any() else float("nan")

    near = ndi.binary_dilation(mask2d, ST8, iterations=C.EDGE_ZONE)
    e_pred, e_ref = utils.edges(u) & near, utils.edges(ref) & near
    row["canny_F1"] = utils.boundary_f1(e_pred, e_ref)
    row["canny_chamfer"] = utils.chamfer(e_pred, e_ref)

    lab, n = lesion_list(mask2d)
    valid = brain2d & (np.abs(ref - C.WM_LEVEL) < 2 * C.WM_TOL)
    rows = []
    for i in range(1, n + 1):
        les = lab == i
        ring = ring_of(les, mask2d, valid)
        area = int(les.sum())
        r = np.nan
        if ring.sum() >= 4:
            den = ref[les].mean() - ref[ring].mean()
            r = (u[les].mean() - u[ring].mean()) / den
        rows.append(dict(lesion=i, area=area, size_bin=size_bin(area), R=r,
                         covered=float(seg[les].mean()), detected=bool(seg[les].mean() >= C.DETECT_FRAC)))
    row["R"] = float(np.nanmean([x["R"] for x in rows])) if rows else np.nan
    row["detect_rate"] = float(np.mean([x["detected"] for x in rows])) if rows else np.nan
    row["n_lesions"] = n
    return row, rows
