# MS-lesion extension: how does the regularizer treat small pathological structures?

Extension of the E9 241 project *Geometry-Preserving Medical Image Denoising Using Variational Regularization*.
The healthy-brain study (parent folder) asked how mean / Gaussian / median / bilateral / NLM / Perona-Malik / TV / TGV
affect edges. Here the same methods, solvers, metrics and parameter-selection protocol are applied to
BrainWeb T2 slices with simulated MS lesions, scored against the **true lesion labels** of the simulator, and I look at
lesion loss, contrast loss and boundary shift.

## Data

- Images: BrainWeb custom simulation, moderate MS lesion load, SE T2 (TR 3000 / TE 120 ms), 1 mm, magnitude, INU 0 %,
  `brainweb_msl_{0,1,3,7,9}.mnc.gz` (0 % = clean reference, noise in the others is Rician). Intensities are divided by the
  clean-volume maximum (5271.5), as in the healthy experiments.
- Ground truth: BrainWeb discrete anatomical model of the same phantom, `phantom_1.0mm_msles2_crisp.mnc.gz`
  (labels 0-10; 1 CSF, 2 grey matter, 3 white matter, 10 MS lesion). **Lesion mask = (label == 10).**

The raw `.mnc.gz` files are not tracked in git (download from BrainWeb, see the parent README).

## Ground-truth checks (run before any experiment, `results/ground_truth_checks.txt`)

`code/01_load_and_mask.py` asserts these and stops if one fails:

- all six volumes are 181 x 217 x 181 (z, y, x) with an identical MINC affine (origin -90 / -126 / -72 mm, 1 mm steps,
  same axis order): the labels and the images share one grid;
- lesion voxels = **3512** exactly; **59 connected lesions** (26-connectivity; 81 with 6-connectivity);
  size in voxels: min 1, median 7, max 927. Sizes 1-9: 34 lesions, 10-29: 11, 30-99: 5, 100-499: 7, >= 500: 2;
- overlay: the contour sits on the bright lesions (`figures/ground_truth_overlay_check.png`, six slices, whole slice and
  zoom). Numerically, the clean T2 mean inside the mask is 0.632 against 0.386 in a 1-3 voxel ring around it, 99.6 % of
  lesion voxels are brighter than the ring mean, and shifting the mask by 1 / 2 / 3 voxels lowers the mean inside it
  monotonically (0.564 / 0.494 / 0.442), so the alignment is not off by a voxel.

Many lesions are periventricular, so a large part of the lesion boundary borders CSF.

> Follow-up with synthetic noise, 10 seeds, 54 slices, a tuning / evaluation split, three threshold protocols and bootstrap statistics: see [`followup/README.md`](followup/README.md). It also corrects the use of the word "ceiling" in this first experiment.

## Slices

Chosen from the true mask, same indices for every noise level and method: **101, 96, 106** (largest lesion pixel counts
224, 163, 75; at least 5 slices apart, because neighbouring slices are near duplicates) and **80** (20 lesion pixels, the
small-lesion slice). Together 24 lesions (2D components): 12 small (< 10 px), 5 medium (10-29 px), 7 large (>= 30 px).

## Protocol (unchanged from the healthy experiments)

- Methods: mean, Gaussian, median, bilateral, NLM, Perona-Malik, TV (Chambolle), TGV (Chambolle-Pock); code imported
  from the parent `src/` (`baselines.py`, `tv.py`, `tgv.py`, `utils.py`). Grids in `code/protocol.py` are copied from
  notebooks 05 / 07 (TV 400 iterations, TGV 800 iterations).
- Parameters are selected per method and noise level by best **mean whole-slice PSNR** against the clean slice over the four
  slices. Lesion metrics are never used for selection.
- Rician handling as in notebook 07: sigma estimated from the background of each noisy slice (Rayleigh mean), grids for
  bilateral / TV / TGV scaled with sigma, and every method run on the raw magnitude image and on the
  bias-corrected image sqrt(max(f^2 - 2 sigma^2, 0)). Headline numbers use the **bias-corrected** input; raw results are in
  `results/summary_table_raw.*` and `figures/metrics_vs_noise_raw.png`.
- Estimated sigma (normalised units) at 1 / 3 / 7 / 9 %: 0.0041 / 0.0085 / 0.0185 / 0.0237.
- Sensitivity sweeps (bias-corrected input): TV lambda = c sigma, c in {0.25 ... 8} at all four levels; TGV
  alpha1 = c sigma, c in {0.5, 1, 2, 4}, alpha0 / alpha1 in {0.1 ... 4}, at 3 % and 9 %.

## Metrics

Whole slice: MSE, PSNR, SSIM, runtime. Lesion specific:

- **Segmentation.** One fixed rule for every image: `u > T`. **T = 0.520 (2741 raw) was chosen once on the clean volume**
  as the value that maximises the Dice of `clean > T` against the true mask inside white matter + lesion labels. This
  Dice is only **0.783** over the whole volume (clean slices: 0.869 / 0.826 / 0.779 / 0.818), because lesion voxels at the
  rim are partial-volume and a threshold cannot reproduce the crisp labels. It is the pooled Dice of the clean image over the whole volume, not an upper bound for the slices used here: on the four lesion-rich slices the clean image scores 0.82 (macro) and the oracle threshold gives more. See `followup/README.md`, Task 0.
- **Dice** (zone = white matter + lesion labels, so false alarms in white matter count) and `Dice_near` (zone = lesions
  dilated by 3 voxels, CSF removed; more forgiving) and **boundary F1** (2 px tolerance) of the segmentation against the true mask;
- **Contrast retention** R = (mean lesion - mean surround) / (clean mean lesion - clean mean surround), surround = ring
  between 1 and 3 px from the lesion, grey / white matter pixels only (from the labels), averaged over lesions;
- **Detection** of each 2D lesion (>= 50 % of its pixels segmented), pooled and binned by lesion area. Even the clean image
  detects only 0.83 of the lesions (slice 106: 3 of 7), because tiny partial-volume lesions fall below T;
- **Canny Chamfer / F1** within 4 px of the lesions with the same fixed Canny setting as before, and the mean
  **boundary displacement** (distance of segmentation boundary pixels to the true boundary).

## Results (4 slices, 24 lesions, bias-corrected input)

Mean over slices. Full tables: `results/summary_table_biascorr.md`, `results/summary_by_level.csv`.

| 9 % noise | PSNR | SSIM | Dice | boundary F1 | R | detection | Canny Chamfer | runtime (s) |
|---|---|---|---|---|---|---|---|---|
| Noisy | 32.9 | 0.859 | 0.810 | 0.969 | 1.005 | 0.87 | 0.048 | - |
| Gaussian | 32.2 | 0.899 | 0.805 | 0.961 | 0.931 | 0.78 | 0.057 | 0.00 |
| Bilateral | 34.2 | 0.924 | 0.798 | 0.965 | 0.997 | 0.83 | 0.050 | 0.15 |
| NLM | **36.3** | **0.939** | 0.806 | 0.968 | 0.999 | 0.83 | 0.052 | 0.04 |
| Perona-Malik | 35.0 | 0.934 | 0.815 | 0.967 | 0.970 | 0.78 | 0.057 | 0.01 |
| TV | 35.3 | 0.932 | 0.804 | 0.962 | 0.959 | 0.81 | 0.061 | 0.17 |
| TGV | 35.7 | 0.932 | 0.799 | 0.966 | 0.968 | 0.81 | 0.048 | 0.32 |

(Mean and median: Dice 0.775 / 0.809, R 0.79 / 0.84, PSNR 25-27 dB.)

What the data show:

- **Whole-slice quality.** NLM is best in PSNR / SSIM at 7 and 9 %; TGV is next, then TV (0.4 dB behind TGV at 9 %).
  All of NLM, TV, TGV, bilateral raise PSNR above the noisy image by 1-3.5 dB at 7-9 %; at 1 % only TGV does.
- **Lesion extent (Dice) is not improved by any denoiser.** At every noise level the noisy image, NLM, TV, TGV, median and
  Perona-Malik are within about 0.015 of each other and of the clean image at the same threshold (0.82 on these four slices); only the mean filter is clearly worse (0.775).
  I would not rank TV against TGV on Dice (0.804 vs 0.799 at 9 %): the gap is smaller than the slice-to-slice spread.
- **Contrast retention.** The noisy image keeps R ~ 1 (noise is zero-mean over a lesion), and so do NLM and bilateral. TV
  and TGV lose 3-4 % of the lesion contrast at the PSNR-optimal setting (R 0.959 / 0.968 at 9 %; 0.967 / 0.979 at 7 %), Gaussian 7 %,
  median 16 %, mean 21 %. TGV keeps slightly more contrast than TV at every level (by 0.006-0.012).
- **Small lesions.** At 9 % the 12 lesions below 10 px are detected 8 times in the noisy image (0.67), 7 for NLM / bilateral
  (0.58), 6 for TV and TGV (0.50), 5 for Gaussian, 4 for the mean filter. All 12 medium and large lesions are detected by every method.
  **TV and TGV tie here**; the difference between any two methods is one or two lesions.
- **Boundaries.** Mean boundary displacement is about 2.1 px for every method, set by the threshold-vs-label mismatch, not by the denoiser.
  Boundary F1 is 0.95-0.98 for all methods (mean and median lowest). The only boundary-type metric where TV and TGV differ is Canny
  Chamfer near the lesions at 9 %: TGV 0.048 (same as noisy), TV 0.061.
- **Regularization strength matters far more than the choice between TV and TGV** (`figures/sweep_tv.png`, `figures/sweep_tgv.png`, 9 %):
  TV R falls from 0.98 (lambda = 0.25 sigma) through 0.84 (2 sigma) to 0.50 (8 sigma) while Dice stays about 0.80 until about 2-3 sigma.
  TGV with a small ratio alpha0 / alpha1 = 0.1 keeps R >= 0.946 up to alpha1 = 4 sigma (0.998 at 0.5 sigma, 0.975 at 2 sigma, 0.946 at 4 sigma),
  while with a ratio of 1 or more it behaves like TV (R 0.82-0.84 at alpha1 = 2 sigma, 0.66-0.69 at 4 sigma). At matched strength 2 sigma
  that is PSNR 35.7 dB / R 0.975 for TGV (ratio 0.1) against 30.1 dB / R 0.838 for TV. So TGV's second-order term lets it smooth much more
  before lesion contrast is lost, but the PSNR-selected operating points (alpha1 = sigma, ratio 0.25) do not exploit that.
- **Raw vs bias-corrected.** Bias correction raises PSNR by about 1-3 dB at the higher noise levels; the qualitative picture is
  unchanged (`figures/metrics_vs_noise_raw.png`).

Short summary: at the noise levels of these volumes (1-9 %) no denoiser beats the noisy image on lesion extent or small-lesion detection with a
fixed threshold; PSNR-tuned TV and TGV cost 3-4 % of lesion contrast and one or two small lesions, NLM and bilateral cost almost none,
and mean / median / Gaussian lose the most. TGV is slightly better than TV on contrast and Canny distance, equal on detection and Dice.
The clearest TGV advantage is in the sweep: with a small alpha0 / alpha1 it can be run much more strongly than TV without losing lesion contrast.

## Limitations

- **Synthetic phantom, not clinical data.** Results describe behaviour on simulated pathology with simulated noise.
- **Small sample.** 4 slices, 24 lesions, only 12 small ones; one lesion is about 8 percentage points of the small-lesion detection rate.
  A single noise realization per level (the BrainWeb files), so no confidence intervals are given and the small differences between
  TV, TGV, NLM and the noisy image should be treated as ties.
- **Threshold segmentation.** One global threshold (T = 0.52) inside white matter + lesion labels. The zone is taken from the true labels,
  so false alarms in grey matter and CSF are not penalised. The clean image at the same threshold (Dice 0.78 over the whole volume, 0.82 on these slices, detection 0.83) shows
  that part of the error comes from the segmentation rule, not from the denoising (this is a reference value, not an upper bound; see `followup/README.md`).
- **Periventricular lesions.** Most lesions touch the ventricles, where CSF is as bright as the lesions in T2; contrast retention uses a
  grey / white matter surround, so the CSF side of a lesion does not enter R.
- **Oracle-PSNR tuning**, as in the healthy experiments: the selected parameters use the clean image and favour PSNR, not lesions.
  The selected TV lambda (0.5 sigma) is at the lower edge of the protocol grid (the sweep shows smaller lambda would keep more contrast);
  this was left unchanged on purpose.
- **Rician bias.** The simple pre-correction with a background-estimated sigma is approximate; at low SNR it also changes intensities near CSF/skull.
- **Runtimes** are single-thread NumPy timings on one 217 x 181 slice (7 % noise, best of 3), not optimized.

## Reproduce

```
cd code
python run_all.py          # about 6 min, runs the five steps below
```

Needs the five `brainweb_msl_*.mnc.gz` volumes and `phantom_1.0mm_msles2_crisp.mnc.gz` in this folder.

| step | script | writes |
|---|---|---|
| 1 | `01_load_and_mask.py` | `ground_truth_checks.txt`, `ground_truth.npz`, `threshold.json`, `slices.json`, overlay and montage figures |
| 2 | `02_denoise_and_evaluate.py` | `slice_metrics.csv`, `lesion_metrics.csv`, `best_params.json`, `runtime.csv`, `restored.npz` |
| 3 | `03_parameter_sweeps.py` | `sweep_tv.csv`, `sweep_tgv.csv` |
| 5 | `05_sanity_checks.py` | `sanity_checks.txt` |
| 4 | `04_figures_and_tables.py` | summary tables, all figures |

`code/config.py` holds every setting (seed, noise levels, label file, slice selection, metric parameters, sweep ranges);
the parent folder's `src/` is imported, nothing there is modified. The code uses no randomness (the noisy data are the BrainWeb
files); `SEED` is set for completeness.

## Sanity checks (`results/sanity_checks.txt`)

- a mask scored against itself gives Dice 1; the clean image at the fixed threshold gives R = 1 and its own reference Dice / detection (the sanity_checks.txt of this first run calls that value a "ceiling"; it is not one, see `followup/README.md`);
- my TV matches `skimage.restoration.denoise_tv_chambolle` (max difference < 5e-4 at lambda = 0.03, 0.06, 0.1);
- every lesion is brighter than its grey / white matter surround (min contrast 0.18-0.30 in normalised units per slice);
- all volumes are 181 x 217 x 181 and share one affine with the label volume.

## Figures

`ground_truth_overlay_check.png`, `montage_noise_levels.png`, `selected_slices_mask.png`, `metrics_vs_noise.png` (+ `_raw`),
`sweep_tv.png`, `sweep_tgv.png`, `detection_by_size.png`, `zoom_small_lesion.png`, `error_maps_segmentation.png`.
