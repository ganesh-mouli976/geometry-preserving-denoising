"""Step 1: load the volumes and the lesion labels, run the ground-truth checks, choose the threshold,
pick slices, make the montage. Stops (assert) if a ground-truth check fails."""
import json
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

import config as C
import lesion_utils as L

plt.rcParams.update({"figure.dpi": 100, "image.interpolation": "nearest"})
out = []

# ---- grid check: shape, affine (start + 1 mm step + axis order) of labels and every image volume
lab_img = nib.load(C.DATA_DIR / C.LABEL_FILE)
ref_aff = lab_img.affine
out.append(f"label volume {lab_img.shape}, dtype {lab_img.get_data_dtype()}, affine diag {np.diag(ref_aff)[:3]}, "
           f"origin {ref_aff[:3, 3]}")
assert lab_img.shape == (181, 217, 181)
for p in [0] + C.NOISE_LEVELS:
    im = nib.load(C.DATA_DIR / f"brainweb_msl_{p}.mnc.gz")
    assert im.shape == lab_img.shape and np.allclose(im.affine, ref_aff), p
    out.append(f"brainweb_msl_{p}: shape {im.shape}, affine identical to the label volume  OK")

labels = L.load_labels()
vals, counts = np.unique(labels, return_counts=True)
out.append("label counts: " + ", ".join(f"{int(v)}:{int(c)}" for v, c in zip(vals, counts)))
gt = L.ground_truth(labels)
mask = gt["mask"]
nvox = int(mask.sum())
out.append(f"lesion voxels (label 10) = {nvox}")
assert nvox == 3512, nvox

# ---- lesion count and sizes in 3D
lab3, n26 = ndi.label(mask, L.ST26)
sz = np.bincount(lab3.ravel())[1:]
_, n6 = ndi.label(mask, L.ST6)
out.append(f"connected lesions: {n26} (26-connectivity), {n6} (6-connectivity)")
out.append(f"size in voxels (26-conn): min {sz.min()}, median {np.median(sz):.0f}, max {sz.max()}")
for lo, hi in [(1, 9), (10, 29), (30, 99), (100, 499), (500, 10 ** 9)]:
    out.append(f"  {lo}-{hi if hi < 10**9 else 'inf'} voxels: {int(((sz >= lo) & (sz <= hi)).sum())} lesions")

# ---- volumes
vols = {p: L.load_volume(p) for p in [0] + C.NOISE_LEVELS}
clean = vols[0]

# ---- overlay alignment check, numerically: a 1-3 voxel shift of the mask must lower the mean intensity inside it
ring = ndi.binary_dilation(mask, L.ST6, iterations=3) & ~ndi.binary_dilation(mask, L.ST6, iterations=1)
inside = clean[mask].mean()
shift = [float(clean[np.roll(mask, s, axis=2)].mean()) for s in (1, 2, 3)]
out.append(f"mean clean intensity inside mask {inside:.3f}, in a 1-3 voxel ring around it {clean[ring].mean():.3f}, "
           f"mask shifted 1/2/3 voxels in x: {shift[0]:.3f} / {shift[1]:.3f} / {shift[2]:.3f}")
assert inside > clean[ring].mean() + 0.1 and inside > shift[0] > shift[1] > shift[2], "mask not aligned with the lesions"
out.append(f"fraction of lesion voxels brighter than the mean of their ring: {(clean[mask] > clean[ring].mean()).mean():.3f}")
out.append("alignment check passed")

# ---- the one threshold, chosen on the clean volume only
T, dmax = L.choose_threshold(clean, gt)
out.append(f"threshold T = {T:.3f} ({T * L.clean_scale():.0f} raw), chosen on the clean volume; "
           f"Dice(clean > T inside WM+lesion, true mask) = {dmax:.3f}  (best a threshold can do)")
json.dump(dict(T=T, clean_dice=dmax), open(C.RESULTS / "threshold.json", "w"))
np.savez_compressed(C.RESULTS / "ground_truth.npz", **gt)

big, small, cnt = L.select_slices(mask)
slices = big + ([small] if small is not None else [])
out.append(f"slices {slices}, lesion pixels {[int(cnt[k]) for k in slices]}")
lesions_2d = {int(k): int(L.lesion_list(mask[k])[1]) for k in slices}
out.append(f"lesions per selected slice (2D, 8-conn): {lesions_2d}")
json.dump(dict(slices=slices, large=big, small=small, lesion_pixels={int(k): int(cnt[k]) for k in slices},
               mask_type="ground truth: BrainWeb discrete model, label 10 (MS lesion)", scale=L.clean_scale()),
          open(C.RESULTS / "slices.json", "w"), indent=1)
np.savetxt(C.RESULTS / "lesion_pixels_per_slice.csv", np.c_[np.arange(len(cnt)), cnt], fmt="%d",
           delimiter=",", header="slice,lesion_pixels", comments="")
open(C.RESULTS / "ground_truth_checks.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))

# ---- overlay figure for the check: several slices across the lesion range, whole slice and zoom
zs = [60, 80, 96, 101, 106, 112]
fig, ax = plt.subplots(2, len(zs), figsize=(3 * len(zs), 6.4))
for i, z in enumerate(zs):
    ys, xs = np.where(mask[z])
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (108, 90)
    sl = (slice(max(cy - 30, 0), cy + 30), slice(max(cx - 30, 0), cx + 30))
    ax[0, i].imshow(clean[z], cmap="gray", vmin=0, vmax=0.9)
    ax[0, i].contour(mask[z], [0.5], colors="r", linewidths=0.7)
    ax[0, i].set_title(f"slice {z}, {int(mask[z].sum())} lesion px", fontsize=9)
    ax[1, i].imshow(clean[z][sl], cmap="gray", vmin=0, vmax=0.9)
    ax[1, i].contour(mask[z][sl], [0.5], colors="r", linewidths=0.8)
    ax[0, i].axis("off"); ax[1, i].axis("off")
fig.suptitle("ground-truth lesion mask (label 10, red) on the clean 0% T2 volume", fontsize=11)
plt.tight_layout()
fig.savefig(C.FIGS / "ground_truth_overlay_check.png", dpi=150)

# ---- montage: lesion-rich slice at all noise levels
k = big[0]
fig, ax = plt.subplots(2, 5, figsize=(17, 7.2))
for j, p in enumerate([0] + C.NOISE_LEVELS):
    for i, crop in enumerate([None, (60, 160, 40, 140)]):
        a = ax[i, j]
        img, m = vols[p][k], mask[k]
        if crop:
            img, m = img[crop[0]:crop[1], crop[2]:crop[3]], m[crop[0]:crop[1], crop[2]:crop[3]]
        a.imshow(img, cmap="gray", vmin=0, vmax=0.9)
        a.contour(m, [0.5], colors="r", linewidths=0.8)
        a.axis("off")
        if i == 0:
            a.set_title("clean (0%)" if p == 0 else f"{p}% Rician", fontsize=10)
fig.suptitle(f"axial slice {k}, red = ground-truth lesion mask", fontsize=11)
plt.tight_layout()
fig.savefig(C.FIGS / "montage_noise_levels.png", dpi=200)

fig, ax = plt.subplots(1, len(slices), figsize=(4.2 * len(slices), 4.4))
for a, s in zip(ax, slices):
    a.imshow(clean[s], cmap="gray", vmin=0, vmax=0.9)
    a.contour(mask[s], [0.5], colors="r", linewidths=0.8)
    a.set_title(f"slice {s}  ({int(cnt[s])} lesion px)", fontsize=9)
    a.axis("off")
fig.suptitle("selected slices, ground-truth lesion mask", fontsize=10)
plt.tight_layout()
fig.savefig(C.FIGS / "selected_slices_mask.png", dpi=200)
print("done")
