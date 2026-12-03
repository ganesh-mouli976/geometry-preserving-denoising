"""Step 1: load the five volumes, check them, build the proxy lesion mask, pick slices, montage."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import lesion_utils as L
from src import utils

plt.rcParams.update({"figure.dpi": 100, "image.interpolation": "nearest"})

# ---- load + checks
vols = {0: L.load_volume(0)}
for p in C.NOISE_LEVELS:
    vols[p] = L.load_volume(p)

rows = []
for p, v in vols.items():
    assert v.shape == (181, 217, 181), v.shape
    rows.append(dict(noise=p, shape=v.shape, vmin=float(v.min()), vmax=float(v.max()),
                     bg_mean=float(v[vols[0] < C.BG_THRESH].mean())))
    print(rows[-1])
print("scale (clean max) =", L.clean_scale())

# ---- proxy mask
pm = L.build_proxy_mask(vols[0])
mask = pm["mask"]
print("proxy mask voxels:", int(mask.sum()))
np.savez_compressed(C.RESULTS / "proxy_mask.npz", **pm)

big, small, cnt = L.select_slices(mask)
slices = big + ([small] if small is not None else [])
print("slices:", slices, "lesion pixels:", [int(cnt[k]) for k in slices])
json.dump(dict(slices=slices, large=big, small=small, lesion_pixels={int(k): int(cnt[k]) for k in slices},
               mask_type="proxy mask from clean image", scale=L.clean_scale()),
          open(C.RESULTS / "slices.json", "w"), indent=1)

# lesion pixel counts per slice (for the README)
np.savetxt(C.RESULTS / "lesion_pixels_per_slice.csv", np.c_[np.arange(len(cnt)), cnt], fmt="%d",
           delimiter=",", header="slice,lesion_pixels", comments="")

# ---- montage: lesion-rich slice at all noise levels, mask contour overlaid
k = big[0]
fig, ax = plt.subplots(2, 5, figsize=(17, 7.2))
for j, p in enumerate([0] + C.NOISE_LEVELS):
    for i, crop in enumerate([None, (60, 160, 40, 140)]):
        a = ax[i, j]
        img = vols[p][k]
        m = mask[k]
        if crop:
            img, m = img[crop[0]:crop[1], crop[2]:crop[3]], m[crop[0]:crop[1], crop[2]:crop[3]]
        a.imshow(img, cmap="gray", vmin=0, vmax=0.9)
        a.contour(m, [0.5], colors="r", linewidths=0.8)
        a.axis("off")
        if i == 0:
            a.set_title("clean (0%)" if p == 0 else f"{p}% Rician", fontsize=10)
fig.suptitle(f"axial slice {k}, red = proxy mask from clean image", fontsize=11)
plt.tight_layout()
fig.savefig(C.FIGS / "montage_noise_levels.png", dpi=200)

# ---- overlay check: selected slices
fig, ax = plt.subplots(1, len(slices), figsize=(4.2 * len(slices), 4.4))
for a, s in zip(ax, slices):
    a.imshow(vols[0][s], cmap="gray", vmin=0, vmax=0.9)
    a.contour(mask[s], [0.5], colors="r", linewidths=0.8)
    a.set_title(f"slice {s}  ({int(cnt[s])} lesion px)", fontsize=9)
    a.axis("off")
fig.suptitle("selected slices, proxy mask from clean image", fontsize=10)
plt.tight_layout()
fig.savefig(C.FIGS / "selected_slices_mask.png", dpi=200)
print("done")
