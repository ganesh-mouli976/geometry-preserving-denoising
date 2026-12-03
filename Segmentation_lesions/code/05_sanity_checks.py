"""Step 5: sanity checks. Writes results/sanity_checks.txt."""
import numpy as np
from skimage.restoration import denoise_tv_chambolle

import config as C
import lesion_utils as L
from common import load_context
from src.tv import tv_chambolle

slices, ctx = load_context()
out = []

# 1. clean slice against itself under the chosen threshold
for k in slices:
    c = ctx[k]
    seg = L.segment(c["ref"], c["zone"])
    d = L.dice(seg, c["mask"])
    row, _ = L.slice_metrics(c["ref"], c["ref"], c["mask"], c["zone"], c["roi_wide"], c["brain"])
    assert d == 1.0 and row["Dice"] == 1.0 and row["boundary_F1"] == 1.0, (k, d, row)
    assert abs(row["R"] - 1.0) < 1e-9 and row["detect_rate"] == 1.0
    out.append(f"slice {k}: Dice(clean, mask) = {d:.3f}, contrast retention = {row['R']:.3f}, detection = {row['detect_rate']:.2f}  OK")

# 2. TV against scikit-image on a lesion slice
k = slices[0]
f = ctx[k]["noisy"][7]
for lam in (0.03, 0.06, 0.1):
    a = tv_chambolle(f, lam, n_iter=10000, tol=0)
    b = denoise_tv_chambolle(f, weight=lam, eps=1e-12, max_num_iter=20000)
    diff = np.abs(a - b).max()
    assert diff < 2e-3, diff
    out.append(f"TV vs skimage, lam={lam}: max |diff| = {diff:.2e}  OK")

# 3. mask overlay: lesion pixels are much brighter than their surrounding normal tissue
for k in slices:
    c = ctx[k]
    lab, n = L.lesion_list(c["mask"])
    contrasts = []
    for i in range(1, n + 1):
        les = lab == i
        ring = L.ring_of(les, c["mask"], c["brain"] & (np.abs(c["ref"] - C.WM_LEVEL) < 2 * C.WM_TOL))
        if ring.sum() >= 4:
            contrasts.append(c["ref"][les].mean() - c["ref"][ring].mean())
    assert np.min(contrasts) > 0.1
    out.append(f"slice {k}: {n} lesions, min lesion-surround contrast {np.min(contrasts):.2f} (normalised units)  OK")

# 4. grid / orientation of the volumes
for p in [0] + C.NOISE_LEVELS:
    assert L.load_volume(p).shape == (181, 217, 181)
out.append("all volumes 181 x 217 x 181 (z, y, x)  OK")

open(C.RESULTS / "sanity_checks.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
