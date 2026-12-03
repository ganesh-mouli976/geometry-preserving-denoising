"""Parameter grids: identical to notebooks 05 / 07 of the healthy-brain project."""
import config as C
from src import baselines as B
from src.tv import tv_chambolle
from src.tgv import tgv_denoise

METHODS = ["Mean", "Gaussian", "Median", "Bilateral", "NLM", "Perona-Malik", "TV", "TGV"]


def tv_fn(f, lam):
    return tv_chambolle(f, lam, n_iter=C.TV_ITERS)


def tgv_fn(f, alpha1, alpha0):
    return tgv_denoise(f, alpha1, alpha0, n_iter=C.TGV_ITERS)


def grids(s):
    """Grids for the bilateral filter, TV and TGV are scaled with the noise level s."""
    return {
        "Mean":         (B.mean_filter,      [dict(size=k) for k in (3, 5, 7)]),
        "Gaussian":     (B.gaussian_filter,  [dict(sigma=k) for k in (0.5, 0.8, 1.0, 1.5, 2.0, 3.0)]),
        "Median":       (B.median_filter,    [dict(size=k) for k in (3, 5, 7)]),
        "Bilateral":    (B.bilateral_filter, [dict(sigma_color=c * s, sigma_spatial=sp) for c in (1, 2, 3) for sp in (1.5, 2.5, 4)]),
        "NLM":          (B.nlm_filter,       [dict(h=h) for h in (0.4, 0.6, 0.8, 1.0, 1.4)]),
        "Perona-Malik": (B.perona_malik,     [dict(kappa=k, n_iter=n) for k in (0.02, 0.05, 0.1) for n in (10, 30, 80)]),
        "TV":           (tv_fn,              [dict(lam=c * s) for c in (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3)]),
        "TGV":          (tgv_fn,             [dict(alpha1=c * s, alpha0=r * c * s) for c in (0.5, 0.75, 1, 1.5, 2) for r in (0.1, 0.25, 0.5, 1, 2, 4)]),
    }
