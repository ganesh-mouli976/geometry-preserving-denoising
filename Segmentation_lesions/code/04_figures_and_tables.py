"""Step 4: summary tables and figures from the CSV files of steps 2 and 3."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

import config as C
import lesion_utils as L
from common import load_context
from src import utils

plt.rcParams.update({"figure.dpi": 100, "image.interpolation": "nearest", "font.size": 9})

sm = pd.read_csv(C.RESULTS / "slice_metrics.csv")
lm = pd.read_csv(C.RESULTS / "lesion_metrics.csv")
rt = pd.read_csv(C.RESULTS / "runtime.csv").set_index("method")["seconds"]
order = ["Noisy", "Mean", "Gaussian", "Median", "Bilateral", "NLM", "Perona-Malik", "TV", "TGV"]
cols = dict(zip(order, plt.rcParams["axes.prop_cycle"].by_key()["color"] + ["k"]))
VAR = "biascorr"          # main variant in figures; raw is in the tables

# ---------------------------------------------------------------- tables
metrics = ["PSNR", "SSIM", "Dice", "Dice_near", "boundary_F1", "displacement", "canny_F1", "canny_chamfer", "R", "detect_rate"]
mean = sm.groupby(["variant", "level", "method"])[metrics].mean().reset_index()
mean["runtime_s"] = mean["method"].map(rt)
mean.to_csv(C.RESULTS / "summary_by_level.csv", index=False)

for var in ["biascorr", "raw"]:
    d = mean[mean.variant == var]
    cols_out = ["PSNR", "SSIM", "Dice", "boundary_F1", "R", "detect_rate", "canny_chamfer"]
    tab = d.pivot(index="method", columns="level", values=cols_out).reindex(order)
    tab.round(3).to_csv(C.RESULTS / f"summary_table_{var}.csv")
    with open(C.RESULTS / f"summary_table_{var}.md", "w") as fh:
        for m in cols_out:
            fh.write(f"**{m}** ({var})\n\n")
            fh.write(tab[m].round(3).to_markdown() + "\n\n")

# per-size detection
det = (lm.groupby(["variant", "level", "method", "size_bin"])["detected"].agg(["mean", "count"]).reset_index())
det.to_csv(C.RESULTS / "detection_by_size.csv", index=False)

# per-slice lesion table (small-lesion slice separately visible)
sm[sm.variant == VAR].pivot_table(index=["level", "method"], columns="slice", values=["Dice", "R"]).round(3) \
    .to_csv(C.RESULTS / "per_slice_dice_R.csv")

# ---------------------------------------------------------------- 1. metric vs noise
panels = [("PSNR", "PSNR (dB)"), ("SSIM", "SSIM"), ("Dice", "lesion Dice"), ("boundary_F1", "lesion boundary F1"),
          ("R", "contrast retention R"), ("detect_rate", "detection rate")]
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
d = mean[mean.variant == VAR]
for a, (k, lab) in zip(ax.ravel(), panels):
    for m in order:
        g = d[d.method == m]
        a.plot(g.level, g[k], marker="o", ms=4, color=cols[m], label=m, lw=2.6 if m in ("TV", "TGV") else 1.1,
               ls="--" if m == "Noisy" else "-")
    a.set_xlabel("BrainWeb noise (%)"); a.set_ylabel(lab); a.grid(alpha=0.3); a.set_xticks(C.NOISE_LEVELS)
ax[0, 0].legend(fontsize=7)
fig.suptitle("MS-lesion slices, bias-corrected input, mean over 4 slices, ground-truth lesion mask", fontsize=10)
plt.tight_layout()
fig.savefig(C.FIGS / "metrics_vs_noise.png", dpi=200)

# raw-input version of the same figure
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
d = mean[mean.variant == "raw"]
for a, (k, lab) in zip(ax.ravel(), panels):
    for m in order:
        g = d[d.method == m]
        a.plot(g.level, g[k], marker="o", ms=4, color=cols[m], label=m, lw=2.6 if m in ("TV", "TGV") else 1.1,
               ls="--" if m == "Noisy" else "-")
    a.set_xlabel("BrainWeb noise (%)"); a.set_ylabel(lab); a.grid(alpha=0.3); a.set_xticks(C.NOISE_LEVELS)
ax[0, 0].legend(fontsize=7)
fig.suptitle("same, raw magnitude input (no bias correction)", fontsize=10)
plt.tight_layout()
fig.savefig(C.FIGS / "metrics_vs_noise_raw.png", dpi=200)

# ---------------------------------------------------------------- 2. metric vs parameter
tv = pd.read_csv(C.RESULTS / "sweep_tv.csv").groupby(["level", "c"])[["PSNR", "SSIM", "Dice", "boundary_F1", "R", "detect_rate"]].mean().reset_index()
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, (k, lab) in zip(ax, [("PSNR", "PSNR (dB)"), ("Dice", "lesion Dice"), ("R", "contrast retention R"), ("detect_rate", "detection rate")]):
    for lev, g in tv.groupby("level"):
        a.semilogx(g.c, g[k], "o-", ms=4, label=f"{lev}%")
    a.set_xlabel("lambda / sigma"); a.set_ylabel(lab); a.grid(alpha=0.3)
ax[0].legend(fontsize=8, title="noise")
fig.suptitle("TV: sensitivity to lambda", fontsize=10)
plt.tight_layout()
fig.savefig(C.FIGS / "sweep_tv.png", dpi=200)

tgv = pd.read_csv(C.RESULTS / "sweep_tgv.csv").groupby(["level", "c", "ratio"])[["PSNR", "Dice", "R", "detect_rate"]].mean().reset_index()
levels = sorted(tgv.level.unique())
fig, ax = plt.subplots(len(levels), 4, figsize=(15, 3.4 * len(levels)))
ax = np.atleast_2d(ax)
for i, lev in enumerate(levels):
    for j, (k, lab) in enumerate([("PSNR", "PSNR (dB)"), ("Dice", "lesion Dice"), ("R", "contrast retention R"), ("detect_rate", "detection rate")]):
        piv = tgv[tgv.level == lev].pivot(index="c", columns="ratio", values=k)
        im = ax[i, j].imshow(piv.values, aspect="auto", cmap="viridis", origin="lower")
        ax[i, j].set_xticks(range(len(piv.columns))); ax[i, j].set_xticklabels(piv.columns)
        ax[i, j].set_yticks(range(len(piv.index))); ax[i, j].set_yticklabels(piv.index)
        ax[i, j].set_xlabel("alpha0 / alpha1"); ax[i, j].set_ylabel("alpha1 / sigma")
        ax[i, j].set_title(f"{lab}, {lev}% noise", fontsize=9)
        for (a_, b_), val in np.ndenumerate(piv.values):
            ax[i, j].text(b_, a_, f"{val:.2f}" if k != "PSNR" else f"{val:.1f}", ha="center", va="center", fontsize=6, color="w")
        plt.colorbar(im, ax=ax[i, j], fraction=0.046)
fig.suptitle("TGV: sensitivity to alpha1 and alpha0", fontsize=10)
plt.tight_layout()
fig.savefig(C.FIGS / "sweep_tgv.png", dpi=200)

# ---------------------------------------------------------------- 3. detection by lesion size
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for a, lev in zip(ax, [3, 9]):
    dd = det[(det.variant == VAR) & (det.level == lev)]
    w = 0.09
    for i, m in enumerate(order):
        g = dd[dd.method == m].set_index("size_bin").reindex(C.SIZE_LABELS)
        a.bar(np.arange(3) + (i - 4) * w, g["mean"].values, w, color=cols[m], label=m)
    n = dd[dd.method == "TV"].set_index("size_bin").reindex(C.SIZE_LABELS)["count"].values
    a.set_xticks(range(3)); a.set_xticklabels([f"{s}\n(n={int(c)})" for s, c in zip(C.SIZE_LABELS, n)])
    a.set_title(f"{lev}% noise"); a.set_ylabel("detection rate"); a.grid(alpha=0.3, axis="y")
ax[0].legend(fontsize=7, ncol=3)
plt.tight_layout()
fig.savefig(C.FIGS / "detection_by_size.png", dpi=200)

# ---------------------------------------------------------------- 4. zooms and error maps
slices, ctx = load_context()
R_ = np.load(C.RESULTS / "restored.npz")
LEV = 9
methods = ["Noisy", "Mean", "Gaussian", "Median", "Bilateral", "NLM", "Perona-Malik", "TV", "TGV"]


def get(m, k, lev=LEV, var=VAR):
    return R_[f"{lev}|{var}|{m}|{k}"]


# small lesion in one of the large-load slices: area closest to 8 px
best = None
for k in slices[:3]:
    lab, n = L.lesion_list(ctx[k]["mask"])
    for i in range(1, n + 1):
        area = int((lab == i).sum())
        if 4 <= area <= 14 and (best is None or abs(area - 8) < abs(best[2] - 8)):
            best = (k, i, area, ndi.center_of_mass(lab == i))
k, i, area, (cy, cx) = best
cy, cx = int(round(cy)), int(round(cx))
h = 16
sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
panels_ = [("clean", ctx[k]["ref"])] + [(m, get(m, k)) for m in methods]
panels_ = panels_[:11]
for a, (name, img) in zip(ax.ravel(), panels_):
    a.imshow(img[sl], cmap="gray", vmin=0.1, vmax=0.8)
    a.contour(ctx[k]["mask"][sl], [0.5], colors="r", linewidths=0.8)
    a.contour(L.segment(img, ctx[k]["zone"])[sl], [0.5], colors="c", linewidths=0.8, linestyles="--")
    a.set_title(name, fontsize=9); a.axis("off")
for a in ax.ravel()[len(panels_):]:
    a.axis("off")
fig.suptitle(f"small lesion ({area} px), slice {k}, {LEV}% noise. red: ground truth, cyan dashed: segmentation of the restored image", fontsize=9)
plt.tight_layout()
fig.savefig(C.FIGS / "zoom_small_lesion.png", dpi=200)

# error maps and segmentations around the lesion cluster of the first slice
k = slices[0]
ys, xs = np.where(ctx[k]["mask"])
cy, cx = int(ys.mean()), int(xs.mean())
sl = (slice(cy - 40, cy + 40), slice(cx - 40, cx + 40))
show_m = ["Noisy", "Gaussian", "NLM", "TV", "TGV"]
fig, ax = plt.subplots(3, len(show_m) + 1, figsize=(2.9 * (len(show_m) + 1), 8.6))
ref = ctx[k]["ref"]
ax[0, 0].imshow(ref[sl], cmap="gray", vmin=0, vmax=0.9); ax[0, 0].set_title("clean", fontsize=9)
ax[1, 0].axis("off"); ax[2, 0].imshow(ctx[k]["mask"][sl], cmap="gray"); ax[2, 0].set_title("ground-truth mask", fontsize=9)
for j, m in enumerate(show_m, 1):
    u = get(m, k)
    ax[0, j].imshow(u[sl], cmap="gray", vmin=0, vmax=0.9)
    ax[0, j].set_title(f"{m}  PSNR {utils.psnr(ref, u):.1f}", fontsize=9)
    ax[1, j].imshow(np.abs(u - ref)[sl], cmap="magma", vmin=0, vmax=0.15)
    seg = L.segment(u, ctx[k]["zone"]); msk = ctx[k]["mask"]
    rgb = np.zeros(seg.shape + (3,))
    rgb[seg & msk] = (1, 1, 1); rgb[seg & ~msk] = (1, 0.2, 0.2); rgb[~seg & msk] = (0.2, 0.4, 1)
    ax[2, j].imshow(rgb[sl])
    ax[2, j].set_title(f"Dice {L.dice(seg, msk):.2f}", fontsize=9)
ax[1, 0].set_title("|restored - clean|", fontsize=9)
for a in ax.ravel():
    a.axis("off")
fig.suptitle(f"slice {k}, {LEV}% noise. bottom: white = TP, red = FP, blue = FN", fontsize=9)
plt.tight_layout()
fig.savefig(C.FIGS / "error_maps_segmentation.png", dpi=200)
print("figures and tables written")
