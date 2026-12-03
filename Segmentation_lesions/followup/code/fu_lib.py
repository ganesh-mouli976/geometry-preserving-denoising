"""Core functions of the follow-up experiment. All settings come from CFG (set in run_followup.py).

Reuses, by import, the earlier code: lesion_utils (loading, ring_of, ground truth), protocol (TV / TGV
wrappers), src.baselines, src.utils (metrics, bias correction). Nothing in the earlier folders is modified.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

FU = Path(__file__).resolve().parents[1]                 # Segmentation_lesions/followup
ROOT = FU.parent                                         # Segmentation_lesions
sys.path.insert(0, str(ROOT / "code"))
import lesion_utils as L                                 # noqa: E402  (earlier code: loading, ring_of, labels)
import protocol as P                                     # noqa: E402  (TV / TGV wrappers with the earlier iteration counts)
import config as OLD                                     # noqa: E402  (earlier constants: RING_*, MIN_CONTRAST, BG_THRESH)
from src import baselines as B                           # noqa: E402
from src import utils                                    # noqa: E402

RES, FIGS = FU / "results", FU / "figures"
RES.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
ST8 = np.ones((3, 3), bool)
ST26 = np.ones((3, 3, 3))
CFG, CTX = {}, {}
ROIS = ("brain", "wm")
PROTOS = ("fixed", "otsu", "oracle")


# =============================================================== context
def configure(cfg):
    CFG.update(cfg)
    clean = L.load_volume(0)
    lab = L.load_labels()
    mask = lab == 10
    lab3, nles = ndi.label(mask, ST26)
    sizes = np.bincount(lab3.ravel(), minlength=nles + 1)[1:]
    bins = CFG["size_bins"]                                   # (small_max_excl, medium_max_incl)
    size_bin = np.where(sizes < bins[0], 0, np.where(sizes <= bins[1], 1, 2))
    tissue = (lab == 2) | (lab == 3)
    cnt = mask.sum((1, 2))
    slices = np.where(cnt >= CFG["min_voxels"])[0]
    tune, evals = slices[::2], slices[1::2]
    assert set(tune).isdisjoint(set(evals)) and len(tune) + len(evals) == len(slices)   # sanity check 4
    rois = {"brain": np.isin(lab, CFG["brain_labels"]), "wm": (lab == 3) | mask}
    ctx = dict(clean=clean, lab=lab, mask=mask, lab3=lab3, nles=nles, sizes=sizes, size_bin=size_bin,
               tissue=tissue, slices=slices, tune=tune, evals=evals, rois=rois,
               sigma_unit=float(clean[lab == 3].mean()), info={})
    for z in slices:                                          # per-slice lesion / ring bookkeeping
        m2, l2 = mask[z], lab3[z]
        nl = np.zeros(nles); nr = np.zeros(nles); cl = np.zeros(nles); cr = np.zeros(nles)
        li, ri = {}, {}
        for i in np.unique(l2[l2 > 0]):
            les = l2 == i
            ring = L.ring_of(les, m2, tissue[z])
            li[i], ri[i] = np.flatnonzero(les.ravel()), np.flatnonzero(ring.ravel())
            nl[i - 1], nr[i - 1] = les.sum(), ring.sum()
            cl[i - 1], cr[i - 1] = clean[z][les].sum(), clean[z][ring].sum()
        ctx["info"][int(z)] = dict(nl=nl, nr=nr, cl=cl, cr=cr, li=li, ri=ri)
    CTX.clear(); CTX.update(ctx)
    CTX["noise_scale"] = 1.0
    f = RES / "noise_calibration.json"
    if f.exists():
        CTX["noise_scale"] = json.load(open(f))["scale"]
    ft = RES / "fixed_thresholds.json"
    CTX["T_fixed"] = json.load(open(ft)) if ft.exists() else None


def sigma_nom(level):
    """BrainWeb-style noise std: percent x mean white-matter intensity of the clean image (x calibration)."""
    return level / 100.0 * CTX["sigma_unit"] * CTX["noise_scale"]


def rician(A, s, rng):
    n1, n2 = rng.normal(0, s, A.shape), rng.normal(0, s, A.shape)
    return np.sqrt((A + n1) ** 2 + n2 ** 2)


def noisy_slice(z, level, seed):
    rng = np.random.default_rng([int(seed), int(level), int(z)])
    return rician(CTX["clean"][z], sigma_nom(level), rng)


def biascorrect(noisy, z):
    bg = CTX["clean"][z] < OLD.BG_THRESH
    return utils.rician_bias_correct(noisy, utils.estimate_sigma_background(noisy, bg))


# =============================================================== denoisers and grids
def apply(method, u, p, sig):
    if method == "TV":
        return P.tv_fn(u, p["c"] * sig)
    if method == "TGV":
        a1 = p["c"] * sig
        return P.tgv_fn(u, a1, p["r"] * a1)
    if method == "NLM":
        return B.nlm_filter(u, h=p["h"])
    if method == "Bilateral":
        return B.bilateral_filter(u, sigma_color=p["c"] * sig, sigma_spatial=p["sp"])
    if method == "Perona-Malik":
        return B.perona_malik(u, kappa=p["c"] * sig, n_iter=int(round(p["n"])))
    if method == "Gaussian":
        return B.gaussian_filter(u, sigma=p["s"])
    raise ValueError(method)


def axis_values(spec, ks):
    start, factor = spec[0], spec[1]
    return [start * factor ** k for k in ks]


def grid_points(method, ranges):
    """ranges: {axis: [kmin, kmax]} (integer exponents). Returns list of (key, params)."""
    spec = CFG["grids"][method]
    axes = list(spec["axes"])
    out = []
    for ks in itertools.product(*[range(ranges[a][0], ranges[a][1] + 1) for a in axes]):
        p = {a: spec["axes"][a][0] * spec["axes"][a][1] ** k for a, k in zip(axes, ks)}
        if method == "Perona-Malik":
            p["n"] = float(max(1, round(p["n"])))
        out.append((tuple(ks), p))
    return out


# =============================================================== segmentation metrics
def oracle_threshold(u, m, roi):
    pos, neg = np.sort(u[roi & m]), np.sort(u[roi & ~m])
    ts = np.linspace(u[roi].min(), u[roi].max(), 300)
    tp = len(pos) - np.searchsorted(pos, ts, side="right")
    fp = len(neg) - np.searchsorted(neg, ts, side="right")
    d = 2 * tp / np.maximum(2 * tp + fp + (len(pos) - tp), 1)
    return float(ts[int(np.argmax(d))])


def thresholds(u, z, roi_name):
    m, roi = CTX["mask"][z], CTX["rois"][roi_name][z]
    return dict(fixed=CTX["T_fixed"][roi_name], otsu=float(threshold_otsu(u[roi])), oracle=oracle_threshold(u, m, roi))


def seg_counts(seg, m):
    tp = int((seg & m).sum()); fp = int((seg & ~m).sum()); fn = int((~seg & m).sum())
    lab, n = ndi.label(seg, ST8)
    hit = len(np.unique(lab[seg & m]))
    return tp, fp, fn, n - hit


def sums_u(u, z):
    """Per-lesion sums of u over the lesion footprint and its surround ring in slice z."""
    info, uf = CTX["info"][z], u.ravel()
    a = np.zeros((2, CTX["nles"]))
    for i in info["li"]:
        a[0, i - 1], a[1, i - 1] = uf[info["li"][i]].sum(), uf[info["ri"][i]].sum()
    return a


def full_eval(u, z):
    """All segmentation protocols x both ROIs for one slice image. seg[roi, proto] = (tp, fp, fn, fp_comp, thr)."""
    m, l3 = CTX["mask"][z], CTX["lab3"][z]
    seg = np.zeros((2, 3, 5)); cov = np.zeros((2, 3, CTX["nles"]), np.int32)
    for ri, rn in enumerate(ROIS):
        roi = CTX["rois"][rn][z]
        for pi, (pn, t) in enumerate(thresholds(u, z, rn).items()):
            s = (u > t) & roi
            seg[ri, pi, :4] = seg_counts(s, m)
            seg[ri, pi, 4] = t
            cov[ri, pi] = np.bincount(l3[s], minlength=CTX["nles"] + 1)[1:]
    return dict(psnr=utils.psnr(CTX["clean"][z], u), ssim=utils.ssim(CTX["clean"][z], u), seg=seg, cov=cov, su=sums_u(u, z))


def light_eval(u, z):
    """Cheap evaluation used during tuning: PSNR, (tp, fp, fn) in the wm ROI for the Otsu and the fixed
    threshold protocol, and the lesion sums for contrast retention."""
    m, roi = CTX["mask"][z], CTX["rois"]["wm"][z]
    c = np.zeros((2, 3))
    for i, t in enumerate((threshold_otsu(u[roi]), CTX["T_fixed"]["wm"])):
        c[i] = seg_counts((u > t) & roi, m)[:3]
    return dict(psnr=utils.psnr(CTX["clean"][z], u), counts=c, su=sums_u(u, z))


# =============================================================== lesion-level aggregation
def lesion_R(su, zs):
    """su: (..., 2, nles) pooled sums over slices zs. Returns per-lesion R (nan if undefined) with the same leading dims."""
    nl = sum(CTX["info"][z]["nl"] for z in zs); nr = sum(CTX["info"][z]["nr"] for z in zs)
    cl = sum(CTX["info"][z]["cl"] for z in zs); cr = sum(CTX["info"][z]["cr"] for z in zs)
    ok = (nl > 0) & (nr >= 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = cl / nl - cr / nr
        r = (su[..., 0, :] / nl - su[..., 1, :] / nr) / den
    r = np.where(ok & (den > OLD.MIN_CONTRAST), r, np.nan)
    return r


def lesion_voxels(zs):
    return sum(CTX["info"][z]["nl"] for z in zs)


# =============================================================== parallel tasks
def tune_task(args):
    level, seed, z, method, pts = args
    sig = sigma_nom(level)
    ub = biascorrect(noisy_slice(z, level, seed), z)
    out = {"__noisy__": light_eval(ub, z)}
    for key, p in pts:
        out[key] = light_eval(apply(method, ub, p, sig), z)
    return level, seed, z, out


def eval_task(args):
    level, seed, z, cfgs = args                      # cfgs: list of (name, method, params)
    sig = sigma_nom(level)
    raw = noisy_slice(z, level, seed)
    ub = biascorrect(raw, z)
    cache, res = {}, {}
    for name, method, p in cfgs:
        if method == "NoisyRaw":
            u = raw
        elif method == "Noisy":
            u = ub
        else:
            k = (method, json.dumps(p, sort_keys=True))
            if k not in cache:
                cache[k] = apply(method, ub, p, sig)
            u = cache[k]
        res[name] = full_eval(u, z)
    return level, seed, z, res
