"""Second-order total generalized variation (TGV^2) denoising with the Chambolle-Pock primal-dual algorithm.

    min_{u,w}  1/2 ||u - f||^2 + alpha1 * ||grad u - w||_{2,1} + alpha0 * ||E(w)||_{F,1}

with E(w) = 1/2 (grad w + grad w^T) the symmetrized derivative.

TGV:           Bredies, Kunisch, Pock, "Total Generalized Variation",
               SIAM J. Imaging Sci. 3(3):492-526, 2010.  https://doi.org/10.1137/090769521
Primal-dual:   Chambolle, Pock, "A First-Order Primal-Dual Algorithm for Convex Problems
               with Applications to Imaging", J. Math. Imaging Vis. 40:120-145, 2011.
               https://doi.org/10.1007/s10851-010-0251-1
Discretization of the TGV operators follows Knoll et al., Magn. Reson. Med. 65(2):480-491, 2011.
"""
import numpy as np

from .tv import grad, div, rof_energy  # noqa: F401  (grad: forward diff, -div = grad^T)

SQRT2 = np.sqrt(2.0)


def sym_grad(w):
    """E(w) with backward differences. w has shape (2, H, W).

    Returned as (E11, E22, sqrt(2)*E12) so that the euclidean norm of the 3-vector
    equals the Frobenius norm of the symmetric 2x2 tensor.
    """
    dy_w0 = np.zeros_like(w[0]); dy_w0[1:, :] = w[0, 1:, :] - w[0, :-1, :]
    dx_w0 = np.zeros_like(w[0]); dx_w0[:, 1:] = w[0, :, 1:] - w[0, :, :-1]
    dy_w1 = np.zeros_like(w[0]); dy_w1[1:, :] = w[1, 1:, :] - w[1, :-1, :]
    dx_w1 = np.zeros_like(w[0]); dx_w1[:, 1:] = w[1, :, 1:] - w[1, :, :-1]
    # axis 0 is y (rows), axis 1 is x (cols); w[0] is the y-component, w[1] the x-component
    return np.stack([dy_w0, dx_w1, (dx_w0 + dy_w1) / SQRT2])


def sym_grad_T(q):
    """Adjoint of sym_grad."""
    w = np.zeros((2,) + q.shape[1:])
    # E11 = dy w0
    w[0, 1:, :] += q[0, 1:, :]; w[0, :-1, :] -= q[0, 1:, :]
    # E22 = dx w1
    w[1, :, 1:] += q[1, :, 1:]; w[1, :, :-1] -= q[1, :, 1:]
    # sqrt2*E12 = (dx w0 + dy w1) / sqrt2
    t = q[2] / SQRT2
    w[0, :, 1:] += t[:, 1:]; w[0, :, :-1] -= t[:, 1:]
    w[1, 1:, :] += t[1:, :]; w[1, :-1, :] -= t[1:, :]
    return w


def _project(x, radius):
    """Pointwise projection onto the euclidean ball of the given radius (norm over axis 0)."""
    n = np.sqrt((x ** 2).sum(0))
    return x / np.maximum(1.0, n / radius)


def tgv_energy(u, w, f, alpha1, alpha0):
    r = grad(u) - w
    return (0.5 * np.sum((u - f) ** 2)
            + alpha1 * np.sqrt((r ** 2).sum(0)).sum()
            + alpha0 * np.sqrt((sym_grad(w) ** 2).sum(0)).sum())


def tgv_denoise(f, alpha1, alpha0, n_iter=1000, tol=1e-5, return_energy=False, energy_every=10):
    """TGV^2-L2 denoising, Chambolle-Pock with theta = 1.

    Primal x = (u, w), dual y = (p, q), K x = (grad u - w, E w).
        p <- proj_{|p| <= alpha1}(p + sigma (grad ubar - wbar))
        q <- proj_{|q|_F <= alpha0}(q + sigma E(wbar))
        u <- (u - tau K*_u y + tau f) / (1 + tau)     (prox of the L2 data term)
        w <-  w - tau K*_w y
        xbar <- 2 x_new - x
    with K*_u y = -div p and K*_w y = -p + E^T q.  tau * sigma * ||K||^2 < 1; here
    ||K||^2 <= 12 (Knoll et al. give (17 + sqrt 33) / 2 ~ 11.4), so tau = sigma = 1/sqrt(12).
    """
    f = np.asarray(f, float)
    tau = sigma = 1.0 / np.sqrt(12.0)
    u = f.copy(); w = np.zeros((2,) + f.shape)
    ub, wb = u.copy(), w.copy()
    p = np.zeros_like(w); q = np.zeros((3,) + f.shape)
    energy = []
    for k in range(n_iter):
        p = _project(p + sigma * (grad(ub) - wb), alpha1)
        q = _project(q + sigma * sym_grad(wb), alpha0)
        u_new = (u + tau * div(p) + tau * f) / (1 + tau)
        w_new = w - tau * (-p + sym_grad_T(q))
        ub = 2 * u_new - u
        wb = 2 * w_new - w
        delta = np.linalg.norm(u_new - u) / (np.linalg.norm(u_new) + 1e-12)
        u, w = u_new, w_new
        if return_energy and k % energy_every == 0:
            energy.append((k, tgv_energy(u, w, f, alpha1, alpha0)))
        if delta < tol:
            break
    return (u, w, energy) if return_energy else u
