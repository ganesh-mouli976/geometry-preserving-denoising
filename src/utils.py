"""Data loading, noise models, metrics and contour extraction shared by all notebooks."""
from pathlib import Path
import time

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skimage import feature, draw
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 0
SLICE = 90                     # axial slice of the BrainWeb volume
RICIAN_LEVELS = [1, 3, 7, 9]   # noise percentages available as brainweb_<x>.mnc.gz

# fixed Canny setting used for *every* image so contours are comparable
CANNY = dict(sigma=1.5, low_threshold=0.03, high_threshold=0.08)
TOL = 2                        # pixel tolerance for the boundary F1 score


# ---------------------------------------------------------------- data
def load_volume(noise_pct):
    """BrainWeb T1 volume (axial slices are vol[k])."""
    return np.asarray(nib.load(DATA_DIR / f"brainweb_{noise_pct}.mnc.gz").dataobj)


def load_slice(noise_pct, k=SLICE, scale=None):
    """One axial slice, scaled to roughly [0, 1] using the clean volume maximum."""
    if scale is None:
        scale = load_volume(0).max()
    return load_volume(noise_pct)[k] / scale


def make_phantom(n=256):
    """Synthetic shapes with exactly known boundaries.

    Returns the clean image, a mask of the exact boundary pixels and a dict of
    boxes (r0, r1, c0, c1) that isolate each structure.
    """
    img = np.full((n, n), 0.15)
    label = np.zeros((n, n), int)

    # circle
    rr, cc = draw.disk((70, 70), 45, shape=img.shape)
    img[rr, cc] = 0.85; label[rr, cc] = 1
    # square with sharp corners (rotated 20 deg)
    th = np.deg2rad(20); c, s = np.cos(th), np.sin(th)
    ctr = np.array([70, 185]); h = 38
    pts = np.array([[-h, -h], [-h, h], [h, h], [h, -h]]) @ np.array([[c, -s], [s, c]]).T + ctr
    rr, cc = draw.polygon(pts[:, 0], pts[:, 1], shape=img.shape)
    img[rr, cc] = 0.6; label[rr, cc] = 2
    # thin lines of width 1..4 px
    for i, w in enumerate([1, 2, 3, 4]):
        r0 = 150 + 0
        c0 = 25 + i * 22
        img[r0:r0 + 90, c0:c0 + w] = 0.9; label[r0:r0 + 90, c0:c0 + w] = 3 + i
    # smooth ramp patch (to look at staircasing)
    ramp = np.linspace(0.3, 0.9, 100)[None, :] * np.ones((90, 1))
    img[150:240, 135:235] = ramp; label[150:240, 135:235] = 7

    # exact boundary = one pixel wide inner rim of every object
    lb = label
    er = ndi.grey_erosion(lb, footprint=ndi.generate_binary_structure(2, 1))
    boundary = (lb != er) & (lb > 0)
    boxes = dict(circle=(15, 125, 15, 125), square=(15, 125, 130, 240),
                 lines=(145, 245, 15, 120), ramp=(145, 245, 130, 240))
    return img, boundary, boxes


# ---------------------------------------------------------------- noise
def add_gaussian(img, sigma, seed=SEED):
    rng = np.random.default_rng(seed)
    return img + sigma * rng.standard_normal(img.shape)


def add_rician(img, sigma, seed=SEED):
    rng = np.random.default_rng(seed)
    a = img + sigma * rng.standard_normal(img.shape)
    b = sigma * rng.standard_normal(img.shape)
    return np.hypot(a, b)


def rician_bias_correct(noisy, sigma):
    """Remove the E[f^2] = u^2 + 2 sigma^2 bias of magnitude data."""
    return np.sqrt(np.maximum(noisy ** 2 - 2 * sigma ** 2, 0))


def estimate_sigma_background(noisy, bg_mask):
    """Rayleigh background: mean = sigma * sqrt(pi/2)."""
    return noisy[bg_mask].mean() / np.sqrt(np.pi / 2)


# ---------------------------------------------------------------- metrics
def mse(a, b):
    return float(np.mean((a - b) ** 2))


def psnr(ref, img, data_range=1.0):
    return float(peak_signal_noise_ratio(ref, img, data_range=data_range))


def ssim(ref, img, data_range=1.0):
    return float(structural_similarity(ref, img, data_range=data_range))


def edges(img, **kw):
    """Canny edge map with the fixed project setting."""
    p = {**CANNY, **kw}
    return feature.canny(np.clip(img, 0, 1), **p)


def boundary_f1(pred, gt, tol=TOL):
    """F1 of two boolean edge maps, a pixel matches if the other map has an edge within tol."""
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    d_gt = ndi.distance_transform_edt(~gt)
    d_pr = ndi.distance_transform_edt(~pred)
    prec = np.mean(d_gt[pred] <= tol)
    rec = np.mean(d_pr[gt] <= tol)
    return float(0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))


def chamfer(pred, gt):
    """Symmetric Chamfer distance (pixels): mean of the two directed mean distances."""
    if pred.sum() == 0 or gt.sum() == 0:
        return float(np.hypot(*pred.shape))
    d_gt = ndi.distance_transform_edt(~gt)
    d_pr = ndi.distance_transform_edt(~pred)
    return float(0.5 * (d_gt[pred].mean() + d_pr[gt].mean()))


def evaluate(ref, img, gt_edges=None):
    """All metrics for one restored image. gt_edges defaults to Canny(ref)."""
    if gt_edges is None:
        gt_edges = edges(ref)
    e = edges(img)
    return dict(MSE=mse(ref, img), PSNR=psnr(ref, img), SSIM=ssim(ref, img),
                F1=boundary_f1(e, gt_edges), Chamfer=chamfer(e, gt_edges))


def timed(fn, *args, **kw):
    t = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t


# ---------------------------------------------------------------- helpers
def grid_search(fn, grid, ref, noisy, gt_edges=None, key="PSNR"):
    """Run fn(noisy, **params) for every params dict in grid, keep the one with the best `key`.

    Returns (best_params, best_metrics, best_image) and a list with one row per setting.
    """
    best, rows = None, []
    for params in grid:
        x = fn(noisy, **params)
        m = evaluate(ref, x, gt_edges)
        rows.append({**params, **m})
        if best is None or m[key] > best[1][key]:
            best = (params, m, x)
    return best, rows


def show(images, titles=None, ncols=None, size=3.2, cmap="gray", vmin=0, vmax=1, crop=None):
    """Plot a list of images in a grid (crop = (r0, r1, c0, c1) to zoom in)."""
    import matplotlib.pyplot as plt
    n = len(images)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows))
    axs = np.atleast_1d(axs).ravel()
    for i, ax in enumerate(axs):
        ax.axis("off")
        if i < n:
            im = images[i] if crop is None else images[i][crop[0]:crop[1], crop[2]:crop[3]]
            ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
            if titles is not None:
                ax.set_title(titles[i], fontsize=9)
    plt.tight_layout()
    return fig
