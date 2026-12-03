"""Step 5: sanity checks. Writes results/sanity_checks.txt."""
import numpy as np
from skimage.restoration import denoise_tv_chambolle

import config as C
import lesion_utils as L
from common import load_context
from src.tv import tv_chambolle

slices, ctx = load_context()
out = []

# 1. self-comparison: a mask scored against itself, and the clean image at its own threshold
for k in slices:
    c = ctx[k]
    assert L.dice(c["mask"], c["mask"]) == 1.0
    row, _ = L.slice_metrics(c["ref"], c["ref"], c["mask"], c["zone"], c["zone_near"], c["tissue"])
    assert abs(row["R"] - 1.0) < 1e-9 and row["detect_rate"] <= 1.0
    out.append(f"slice {k}: Dice(mask, mask) = 1.000; clean image at the fixed threshold: Dice = {row['Dice']:.3f} "
               f"(ceiling for any restored image), R = {row['R']:.3f}, detection = {row['detect_rate']:.2f}  OK")

# 2. TV against scikit-image on a lesion slice
k = slices[0]
f = ctx[k]["noisy"][7]
for lam in (0.03, 0.06, 0.1):
    a = tv_chambolle(f, lam, n_iter=10000, tol=0)
    b = denoise_tv_chambolle(f, weight=lam, eps=1e-12, max_num_iter=20000)
    diff = np.abs(a - b).max()
    assert diff < 2e-3, diff
    out.append(f"TV vs skimage, lam={lam}: max |diff| = {diff:.2e}  OK")

# 3. mask overlay: lesions are brighter than the tissue around them
for k in slices:
    c = ctx[k]
    lab, n = L.lesion_list(c["mask"])
    contrasts = []
    for i in range(1, n + 1):
        les = lab == i
        ring = L.ring_of(les, c["mask"], c["tissue"])
        if ring.sum() >= 4:
            contrasts.append(c["ref"][les].mean() - c["ref"][ring].mean())
    assert np.min(contrasts) > 0, contrasts
    out.append(f"slice {k}: {n} lesions, lesion-surround contrast min {np.min(contrasts):.2f}, "
               f"median {np.median(contrasts):.2f} (normalised units)  OK")

# 4. grid / orientation of the volumes
for p in [0] + C.NOISE_LEVELS:
    assert L.load_volume(p).shape == (181, 217, 181)
out.append("all volumes 181 x 217 x 181 (z, y, x)  OK")

open(C.RESULTS / "sanity_checks.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
