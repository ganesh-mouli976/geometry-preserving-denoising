"""Rudin-Osher-Fatemi total variation denoising solved with Chambolle's projection algorithm.

    min_u  1/2 ||u - f||^2 + lam * TV(u)

Chambolle, "An Algorithm for Total Variation Minimization and Applications",
J. Math. Imaging Vis. 20:89-97, 2004.  https://doi.org/10.1023/B:JMIV.0000011325.36760.1e
"""
import numpy as np


def grad(u):
    """Forward differences with Neumann boundary, returns array of shape (2, H, W)."""
    g = np.zeros((2,) + u.shape)
    g[0, :-1, :] = u[1:, :] - u[:-1, :]
    g[1, :, :-1] = u[:, 1:] - u[:, :-1]
    return g


def div(p):
    """Divergence, the negative adjoint of grad (<grad u, p> = -<u, div p>)."""
    d = np.zeros(p.shape[1:])
    d[:-1, :] += p[0, :-1, :]
    d[1:, :] -= p[0, :-1, :]
    d[:, :-1] += p[1, :, :-1]
    d[:, 1:] -= p[1, :, :-1]
    return d


def tv_norm(u):
    return np.sqrt((grad(u) ** 2).sum(0)).sum()


def rof_energy(u, f, lam):
    return 0.5 * np.sum((u - f) ** 2) + lam * tv_norm(u)


def tv_chambolle(f, lam, n_iter=300, tau=0.25, tol=1e-6, return_energy=False):
    """Chambolle's dual projection algorithm.

    The dual variable p (|p| <= 1) is updated with a semi-implicit gradient step
        p <- (p + tau * grad(div p - f / lam)) / (1 + tau * |grad(div p - f / lam)|)
    and the primal solution is recovered as u = f - lam * div p.
    tau <= 1/8 is the bound proven in the paper, tau = 1/4 is what is used in practice (and in
    scikit-image) and converges about twice as fast.
    """
    f = np.asarray(f, float)
    p = np.zeros((2,) + f.shape)
    energy = []
    u = f.copy()
    for k in range(n_iter):
        g = grad(div(p) - f / lam)
        norm = np.sqrt((g ** 2).sum(0))
        p = (p + tau * g) / (1 + tau * norm)
        u_new = f - lam * div(p)
        if return_energy:
            energy.append(rof_energy(u_new, f, lam))
        delta = np.linalg.norm(u_new - u) / (np.linalg.norm(u_new) + 1e-12)
        u = u_new
        if delta < tol:
            break
    return (u, energy) if return_energy else u
