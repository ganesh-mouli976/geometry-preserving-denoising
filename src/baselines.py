"""Classical baseline denoisers (mean, Gaussian, median, bilateral, NLM, Perona-Malik)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma


def mean_filter(f, size=3):
    return ndi.uniform_filter(f, size=size, mode="reflect")


def gaussian_filter(f, sigma=1.0):
    return ndi.gaussian_filter(f, sigma=sigma, mode="reflect")


def median_filter(f, size=3):
    return ndi.median_filter(f, size=size, mode="reflect")


def bilateral_filter(f, sigma_color=0.1, sigma_spatial=2.0):
    return denoise_bilateral(np.clip(f, 0, 1), sigma_color=sigma_color,
                             sigma_spatial=sigma_spatial)


def nlm_filter(f, h=0.8, patch_size=5, patch_distance=6):
    """Non-local means [Buades et al. 2005]; h is given in units of the estimated sigma."""
    sigma = float(np.mean(estimate_sigma(f)))
    return denoise_nl_means(f, h=h * sigma, sigma=sigma, patch_size=patch_size,
                            patch_distance=patch_distance, fast_mode=True)


def perona_malik(f, kappa=0.05, n_iter=30, step=0.2, option=2):
    """Perona-Malik anisotropic diffusion [Perona & Malik 1990], explicit scheme.

    option 1: g = exp(-(|grad|/kappa)^2), option 2: g = 1 / (1 + (|grad|/kappa)^2)
    """
    u = f.astype(float).copy()
    for _ in range(n_iter):
        p = np.pad(u, 1, mode="edge")
        dn = p[:-2, 1:-1] - u
        ds = p[2:, 1:-1] - u
        de = p[1:-1, 2:] - u
        dw = p[1:-1, :-2] - u
        if option == 1:
            g = lambda d: np.exp(-(d / kappa) ** 2)
        else:
            g = lambda d: 1.0 / (1.0 + (d / kappa) ** 2)
        u = u + step * (g(dn) * dn + g(ds) * ds + g(de) * de + g(dw) * dw)
    return u


METHODS = {
    "Mean": mean_filter,
    "Gaussian": gaussian_filter,
    "Median": median_filter,
    "Bilateral": bilateral_filter,
    "NLM": nlm_filter,
    "Perona-Malik": perona_malik,
}
