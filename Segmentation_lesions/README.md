# MS-lesion extension: how does the regularizer treat small pathological structures?

Extension of the E9 241 project *Geometry-Preserving Medical Image Denoising Using Variational Regularization*.
The healthy-brain study (parent folder) asked how mean / Gaussian / median / bilateral / NLM / Perona-Malik / TV / TGV
affect edges. Here the same methods, solvers, metrics and parameter-selection protocol are applied to
BrainWeb T2 slices with simulated MS lesions, and I look at lesion loss, contrast loss and boundary shift.

> **The lesion mask used everywhere is a proxy mask from the clean image, not a ground-truth label.**
> No BrainWeb lesion label / discrete anatomical model file was present in this folder.

## Data

BrainWeb custom simulation, moderate MS lesion load, SE T2 (TR 3000 / TE 120 ms), 1 mm, magnitude, INU 0%,
`brainweb_msl_{0,1,3,7,9}.mnc.gz` (0 % = clean reference). All five volumes are 181 x 217 x 181 in (z, y, x);
axial slices are `vol[k]`. Intensities are divided by the clean-volume maximum (5271.5), exactly as in the
healthy experiments. Noise in the 1-9 % volumes is Rician.

## Proxy lesion mask (limitations first)

Built from the clean 0 % volume only (`code/lesion_utils.py::build_proxy_mask`, settings in `code/config.py`):

1. brain mask (largest eroded component of the head, dilated back) to remove scalp and neck;
2. candidate voxels with 0.417 < u < 0.816 (raw 2200-4300; WM plateau is at 1385, CSF above 4450);
3. keep candidates in a white-matter-rich neighbourhood (local WM fraction > 0.45, 13-voxel window) and at
   least 3 voxels away from CSF cores (the partial-volume rim of ventricles and sulci has lesion-like intensity);
4. 3D opening (drops thin sheets), connected components >= 8 voxels;
5. lesion-bearing zone = mask dilated by 3 voxels; the mask is the threshold re-applied inside this zone, so that
   `segment(clean) == mask` exactly.

Consequences you should keep in mind:

- It is a *lesion-like bright blob in white matter* detector, not the simulator's labels. Lesions that touch
  ventricles or cortex are partly or fully excluded, and a few non-lesion bright structures may be included.
- The segmentation of every restored image uses the same threshold (0.417, chosen once on the clean volume) and is
  restricted to the same zone. This removes false positives elsewhere in the brain, so Dice here measures
  *fidelity of the lesions' extent*, not false alarms over the whole slice. `Dice_wide` (threshold inside the wider
  WM region, no zone) is also in the CSV, but it is dominated by non-lesion bright structures (about 0.47 for all
  methods) and is not informative.
- Because the mask is the thresholded clean image, the noisy / smoothed images are scored on how well they
  reproduce a threshold, which favours methods that keep intensities unbiased.

If the true labels (BrainWeb "MS lesion" discrete model, same moderate severity) are added to this folder, only
`build_proxy_mask` needs to be replaced; everything downstream reads the mask from `results/proxy_mask.npz`.

## Slices

Chosen from the proxy mask, same indices for every noise level and method:
**101, 96, 106** (largest lesion pixel counts: 309, 187, 139; at least 5 slices apart, because neighbouring slices
are near duplicates) and **69** (19 lesion pixels, the small-lesion slice). Together 33 lesions (2D components):
15 small (< 10 px), 10 medium (10-29 px), 8 large (>= 30 px).

## Protocol (unchanged from the healthy experiments)

- Methods: mean, Gaussian, median, bilateral, NLM, Perona-Malik, TV (Chambolle), TGV (Chambolle-Pock); code imported
  from the parent `src/` (`baselines.py`, `tv.py`, `tgv.py`, `utils.py`). Grids in `code/protocol.py` are copied from
  notebooks 05 / 07 (TV 400 iterations, TGV 800 iterations).
- Parameters are selected per method and noise level by best **mean whole-slice PSNR** against the clean slice over the four
  slices. Lesion metrics are never used for selection.
- Rician handling as in notebook 07: sigma estimated from the background of each noisy slice (Rayleigh mean), grids for
  bilateral / TV / TGV scaled with sigma, and every method run on the raw magnitude image and on the
  bias-corrected image sqrt(max(f^2 - 2 sigma^2, 0)). Main figures and the headline numbers use the
  **bias-corrected** input; raw results are in `results/summary_table_raw.*` and `figures/metrics_vs_noise_raw.png`.
- Estimated sigma (normalised units) at 1 / 3 / 7 / 9 %: 0.0041 / 0.0085 / 0.0186 / 0.0238.
- Sensitivity sweeps (bias-corrected input): TV lambda = c sigma, c in {0.25 ... 8} at all four levels; TGV
  alpha1 = c sigma, c in {0.5, 1, 2, 4}, alpha0 / alpha1 in {0.1 ... 4}, at 3 % and 9 %.

## Metrics

Whole slice: MSE, PSNR, SSIM, runtime. Lesion specific:

- **Dice** and **boundary F1** (2 px tolerance) of the segmentation against the reference mask;
- **Contrast retention** R = (mean lesion - mean surround) / (clean mean lesion - clean mean surround), surround = ring
  between 1 and 3 px from the lesion, white-matter pixels only, averaged over lesions;
- **Detection** of each 2D lesion (>= 50 % of its pixels segmented), pooled and binned by lesion area;
- **Canny Chamfer / F1** within 4 px of the lesions with the same fixed Canny setting as before, and the mean
  **boundary displacement** (distance of segmentation boundary pixels to the reference boundary).

## Results (4 slices, 33 lesions, bias-corrected input)

Mean over slices. Full tables: `results/summary_table_biascorr.md`, `results/summary_by_level.csv`.

| 9 % noise | PSNR | SSIM | Dice | boundary F1 | R | detection | runtime (s) |
|---|---|---|---|---|---|---|---|
| Noisy | 32.9 | 0.857 | 0.943 | 0.991 | 0.995 | 0.94 | - |
| Gaussian | 32.2 | 0.899 | 0.949 | 0.993 | 0.936 | 0.94 | 0.00 |
| Bilateral | 34.2 | 0.923 | 0.940 | 0.989 | 0.959 | 0.89 | 0.15 |
| NLM | **36.3** | **0.939** | 0.949 | 0.987 | 0.967 | 0.86 | 0.04 |
| Perona-Malik | 35.0 | 0.935 | 0.942 | 0.988 | 0.940 | 0.86 | 0.01 |
| TV | 35.4 | 0.932 | 0.961 | 0.990 | 0.944 | 0.89 | 0.17 |
| TGV | 35.8 | 0.932 | **0.964** | **0.993** | 0.962 | **0.94** | 0.32 |

(Mean, median: Dice 0.92-0.93, R 0.82-0.83, PSNR 25-27 dB.)

What the data show:

- **Whole-slice quality.** NLM is best in PSNR / SSIM at 7 and 9 %; TGV is next, then TV (about 0.4 dB behind TGV at 9 %).
- **Lesion extent (Dice).** At 9 % TGV 0.964 and TV 0.961 are the best, ahead of the noisy image (0.943), NLM and
  Gaussian (0.949). At 1-3 % all of TV, TGV, NLM and the noisy image are within 0.01.
- **Contrast retention.** The noisy image keeps R ~ 1 (noise is zero-mean over a lesion). Among denoisers NLM (0.967) and
  TGV (0.962) retain most contrast at 9 %, TV 0.944. TV loses more than TGV at every level (e.g. 0.954 vs 0.974 at 7 %).
  Mean / median / Gaussian lose 7-18 %.
- **Small lesions.** At 9 % detection of lesions below 10 px is 0.93 for TGV and Gaussian (and the noisy image), 0.80 for TV
  and bilateral, 0.73 for NLM and Perona-Malik, 0.67 for the mean filter. All methods detect all medium and large lesions.
  Fig. `zoom_small_lesion.png` shows a typical case: the faint top edge of an 8 px lesion falls below the fixed threshold
  after TV / NLM / Perona-Malik but not after TGV.
- **Boundaries.** Segmentation boundary F1 is 0.98-0.99 for everything, i.e. not discriminative here. Mean boundary displacement at 9 %
  is lowest for TV (0.048 px) and TGV / NLM (0.06), versus 0.11 for the noisy image and 0.09-0.14 for Gaussian / median / mean.
  Canny Chamfer near lesions is about the same for TGV and the noisy image (0.069) and worse for the smoothing filters.
- **Regularization strength.** TV Dice and R fall quickly when lambda is above 1 x sigma (R 0.94 -> 0.81 from c = 0.5 to 2 at 9 %),
  while PSNR peaks near c = 0.5 (`figures/sweep_tv.png`). TGV is *not* insensitive: at 9 % contrast retention falls with both alpha1
  and alpha0 / alpha1 (R 0.99 at alpha1 = 0.5 sigma, ratio 0.1, down to 0.63 at alpha1 = 4 sigma, ratio 2). The ratio matters most:
  with a small ratio (0.1, nearly second-order) TGV keeps R = 0.97 and Dice 0.96 even at alpha1 = 2 sigma, where TV with the same
  weight has R about 0.81 and Dice 0.94. With a large ratio TGV approaches TV and loses contrast just as TV does (`figures/sweep_tgv.png`).
  The ratio picked by the PSNR protocol (0.25 at 9 %) happens to be on the favourable side.
- **Raw vs bias-corrected.** Bias correction raises PSNR by about 1-3 dB at the higher noise levels; the qualitative ranking of the methods is
  unchanged (`figures/metrics_vs_noise_raw.png`). At 9 % raw: TGV Dice 0.963, TV 0.960, noisy 0.942.

Short summary: TGV preserved the small lesions slightly better than TV (higher contrast retention and small-lesion detection, equal or
better Dice) at about twice the runtime, and NLM was the best baseline for PSNR / SSIM and contrast but lost small lesions at 9 %.
The differences between TV, TGV and the noisy image in Dice are small (0.01-0.02).

## Limitations

- **Synthetic phantom, not clinical data.** Results describe behaviour on simulated pathology with simulated noise.
- **Proxy mask.** See above; the reference is a thresholded clean image, so Dice / detection mostly measure how
  intensities and edges near the threshold are preserved. Periventricular lesions are largely missing.
- **Small sample.** 4 slices, 33 lesions, only 15 small ones; one lesion is about 7 percentage points of the small-lesion detection rate.
  There is a single noise realization per level (the BrainWeb files), so no confidence intervals are given.
- **Threshold segmentation.** One global threshold on a zone near the lesions; false alarms elsewhere in the brain are not penalised
  (`Dice_wide` is uninformative for the reason given above).
- **Oracle-PSNR tuning**, as in the healthy experiments: the selected parameters use the clean image and favour PSNR, not lesions.
  The selected TV lambda (0.5 sigma) is at the lower edge of the protocol grid (as the sweep shows, smaller lambda would keep more contrast);
  this was left unchanged on purpose.
- **Rician bias.** The simple pre-correction with a background-estimated sigma is approximate; at low SNR it also changes intensities near CSF/skull.
- **Runtimes** are single-thread NumPy timings on one 217 x 181 slice (7 % noise, best of 3), not optimized.

## Reproduce

```
cd code
python run_all.py          # about 6 min, runs the five steps below
```

| step | script | writes |
|---|---|---|
| 1 | `01_load_and_mask.py` | `results/proxy_mask.npz`, `results/slices.json`, mask montages |
| 2 | `02_denoise_and_evaluate.py` | `slice_metrics.csv`, `lesion_metrics.csv`, `best_params.json`, `runtime.csv`, `restored.npz` |
| 3 | `03_parameter_sweeps.py` | `sweep_tv.csv`, `sweep_tgv.csv` |
| 5 | `05_sanity_checks.py` | `sanity_checks.txt` |
| 4 | `04_figures_and_tables.py` | summary tables, all figures |

`code/config.py` holds every setting (seed, noise levels, thresholds, slice selection, metric parameters, sweep ranges);
the parent folder's `src/` is imported, nothing there is modified. The code uses no randomness (the noisy data are the BrainWeb
files); `SEED` is set for completeness.

## Sanity checks (`results/sanity_checks.txt`)

- the clean slice against itself under the chosen threshold: Dice = 1, boundary F1 = 1, R = 1, detection = 1 on all four slices;
- my TV matches `skimage.restoration.denoise_tv_chambolle` (max difference < 5e-4 at lambda = 0.03, 0.06, 0.1);
- every proxy-mask lesion is at least 0.15 (normalised units) brighter than its surround, and the overlay aligns visually with
  the lesions (`figures/selected_slices_mask.png`, `figures/montage_noise_levels.png`);
- all volumes are 181 x 217 x 181.

## Figures

`montage_noise_levels.png`, `selected_slices_mask.png`, `metrics_vs_noise.png` (+ `_raw`), `sweep_tv.png`, `sweep_tgv.png`,
`detection_by_size.png`, `zoom_small_lesion.png`, `error_maps_segmentation.png`.
