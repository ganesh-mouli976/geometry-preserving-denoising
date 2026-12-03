# Follow-up: lesion preservation under fair thresholds, many noise seeds and tuned parameters

Follow-up to the first lesion experiment (`../README.md`: 4 slices, 24 lesions, one noise draw, 9 % noise, threshold from the clean image,
PSNR-tuned parameters). Nothing in the earlier code, results or figures was changed; everything new is in this folder and imports the
earlier solvers, baselines, metrics, ring / contrast code and loaders. Run it with `python code/run_followup.py` (stages: `prep task0 noise tune eval stats figures report sanity`; the
configuration is the dictionary at the top of the script).

## What changed against the first experiment

| | first experiment | follow-up |
|---|---|---|
| noise | the downloaded Rician volumes, 1 draw, 1 / 3 / 7 / 9 % | synthetic Rician `M = sqrt((A + n1)^2 + n2^2)`, 3 / 9 / 15 / 20 %, 10 evaluation seeds (0-9), validated against the downloaded volumes |
| slices | 4 hand-picked | all 54 axial slices with >= 15 lesion voxels, alternating split into 27 tuning and 27 evaluation slices |
| lesions | 2D components, 24 | 3D connected components (59 in the volume, 44 touch the evaluation slices), size in voxels |
| segmentation | one fixed threshold | (a) fixed threshold from the clean image, (b) per-image Otsu, (c) per-image oracle threshold; Dice, precision, recall, detection (50 % and 25 %), false-positive components |
| tuning | best mean PSNR on the evaluated slices | tuned on separate slices and separate noise seeds, for four objectives, grids widened until no optimum sits on an edge |
| statistics | none | mean +/- std over seeds, paired differences with bootstrap 95 % CIs |

## Task 0: why was the "Dice ceiling 0.78" not a ceiling?

The first experiment tuned T = 0.52 on the clean volume and reported the clean-image Dice of 0.783 as a ceiling; the noisy image then scored 0.810 on the four slices.
`results/task0_ceiling_diagnosis.csv` has the details; the answer has three parts.

1. **It was a different set of slices.** 0.783 is the pooled Dice of `clean > T` over the whole volume (all slices, many with only tiny lesions). On the four
   lesion-rich slices of the first experiment the same clean image scores 0.823 (mean of slice Dice) / 0.839 (pooled), so the noisy image (0.810 / 0.833) is *below* the clean
   image on the same slices. On the 54 lesion slices the clean pooled Dice is 0.800, on the 27 evaluation slices 0.752 (mean of slice Dice).
2. **Rician noise does not inflate recall.** On the 54 lesion slices (downloaded volumes, T = 0.52, white matter + lesion zone), precision / recall / Dice are clean 0.776 / 0.825 / 0.800,
   raw 9 % noisy 0.766 / 0.822 / 0.793, bias-corrected 0.769 / 0.820 / 0.793: recall is unchanged, precision falls (790 -> 834 white-matter voxels above T).
   Measured mean magnitude bias in white matter is about 0.001 (0.278 -> 0.279, as `E[M^2] = A^2 + 2 sigma^2` predicts for sigma = 0.024), too small to move many voxels over T. Noise moves lesion-rim voxels both ways (52 gained, 61 core voxels lost at 9 %).
   On the four original slices the raw noisy recall is 0.863 against 0.859 for the clean image, a gain of 0.004, with precision 0.803 against 0.820.
3. **The real reference values.** The best threshold for the clean image is an oracle one: in the white matter + lesion zone the oracle global threshold gives Dice 0.783 (whole volume, T = 0.52), 0.800
   (54 lesion slices), 0.845 (four original slices); a per-slice oracle gives a mean slice Dice of 0.789 (54 slices), 0.786 (evaluation slices). On the evaluation slices of this follow-up: clean image
   with the fixed T has precision / recall / Dice 0.722 / 0.791 / 0.752 and detects 0.77 of all and 0.64 of small lesions.

I therefore no longer use the word "ceiling" for the 0.78. It is replaced by "clean-image Dice at the fixed threshold" or "oracle-threshold Dice". The earlier README and the slides were edited in wording only;
the first run's `results/sanity_checks.txt` and its script still print "ceiling" (earlier code and results were not touched).

One more consequence: the noisy image detects **more** small lesions (0.67) than the clean image (0.64) at the fixed threshold. A lesion counts as detected when >= 50 % of its voxels are above T, and noise
pushes borderline voxels of faint small lesions over T (at the price of more false-positive components). "Detection" therefore rewards noise a little, which matters when the noisy image is the reference below.

## Task 1: synthetic noise and its validation

- sigma = noise % x mean white-matter intensity of the clean image (0.280 in normalised units) x a calibration factor; noise is drawn per slice with `default_rng([seed, level, slice])`, so any single image is reproducible independently of run order.
- Validation against `brainweb_msl_{1,3,7,9}` (`results/noise_validation.csv`, `figures/noise_validation.png`): the std of (noisy - clean) in white matter of the downloaded volumes is **0.938 times** the nominal value at every one of the four levels (ratios 0.938 / 0.937 / 0.937 / 0.938),
  so the definition "percent x mean WM intensity" overstates BrainWeb's sigma by 6.2 %. **I fixed the scale to 0.938** (`results/noise_calibration.json`). After the correction, at 9 %: WM residual std 0.02357 (downloaded) vs 0.02356 (synthetic), background mean 0.02972 vs 0.02974 and
  background std 0.01553 vs 0.01555 (Rayleigh), Kolmogorov-Smirnov statistic 0.006 (white-matter residual) and 0.003 (background); the histograms overlap in the tails.
- Bias correction is the first experiment's: `sqrt(max(f^2 - 2 sigma_hat^2, 0))` with sigma_hat from the air background of each slice (blind). Every denoiser and the "Noisy" baseline use the bias-corrected image
  (raw magnitude is evaluated as `NoisyRaw`; it differs from bias-corrected by < 0.015 in precision and in recall at <= 20 %).

## Task 2: slices and lesions

54 slices have >= 15 lesion voxels (slices 50-113, 3323 of the 3512 lesion voxels). Every other slice is a tuning slice (27, 1681 lesion voxels), the rest evaluation slices (27, 1642 voxels). Disjointness is asserted in the code.
Lesions are the 59 connected components (26-connectivity) of the 3D mask; a lesion belongs to a set if it has voxels in its slices and its detection / contrast use the voxels it has in those slices.
Size bins (3D voxels): small < 20 (42 lesions in the volume, **28** touch the evaluation slices), medium 20-100 (8 / **7**), large > 100 (9 / **9**). The bins are not empty, so the cut-offs were kept. TGV time was acceptable (0.5 s per slice), so no subsampling.

## Task 3: threshold protocols and regions of interest

Brain mask = labels 1, 2, 3, 8, 10 as specified. **Inside the full brain mask no intensity threshold can find lesions in T2**: CSF (ventricles and sulci) is brighter than the lesions, so even the clean image with an oracle threshold has Dice 0.036 (per-slice oracle, mean slice Dice;
fixed T = 0.53: 0.03). All three protocols are computed in this region (`roi = brain`, `figures/fig1_segmentation_vs_noise_dicefix_brain_roi.png`) but the numbers are uninformative.
I therefore also evaluate every protocol inside a **white matter + lesion zone** (labels 3 and 10), the first experiment's zone. This zone uses the labels to leave out CSF and grey matter, a limitation shared with the first experiment. **All conclusions below use this zone.**

- (a) **fixed**: T chosen on the clean image to maximise pooled Dice on the tuning slices (T = 0.515 for the white matter zone, 0.530 for the brain mask; `results/fixed_thresholds.json`).
- (b) **Otsu**: per-image Otsu inside the zone. In the white matter zone Otsu picks a threshold of 0.37 (3 % noise) falling to 0.30 (20 %) for the noisy image, against the clean-image threshold of 0.515 and a white matter level of 0.28, so it segments a large part of the white matter: recall 0.98-1.00, precision 0.31 at 3 % falling to 0.06 at 20 %, Dice 0.40 falling to 0.08. Otsu only works once the white matter is smoothed (NLM keeps 0.39-0.42). It is a test of "how well does a denoiser make Otsu work", not of lesion preservation.
- (c) **oracle**: per image, the threshold with the best Dice (upper bound for each image).

Dice, precision and recall are means over the evaluation slices (per-slice values), averaged over seeds; "detected" = the segmentation covers >= 50 % (and separately >= 25 %) of the lesion's voxels in the evaluation slices; false-positive components are 8-connected segmented components that touch no lesion.
Contrast retention R is the first experiment's, per 3D lesion over its evaluation-slice voxels, with a surround ring 1-3 px from the lesion, outside all lesions, inside grey / white matter.

## Task 4: tuning

Methods: Gaussian, bilateral, Perona-Malik, NLM, TV (lambda), TGV (alpha1 and alpha0 = ratio x alpha1). Parameters are tuned on the 27 tuning slices with noise seeds 100 and 101 (not used for evaluation) for each noise level,
then fixed for all evaluation seeds. Four objectives: (i) `psnr` maximum PSNR; (ii) `dice` Dice with the Otsu protocol; (iii) `dicefix` Dice with the fixed-threshold protocol (added because (ii) is degenerate, see above);
(iv) `contrast` maximum R subject to keeping at least 50 % of the method's best PSNR gain over the noisy image (when a method cannot beat the noisy image in PSNR, e.g. Gaussian at 3 %, the best-PSNR setting is used and flagged).
Grids are geometric in units of the true sigma (TV lambda = c sigma, c = 0.125 x sqrt(2)^k; TGV alpha1 = c sigma, c = 0.125 x 2^k, ratio = 0.0625 x 2^k; NLM h, bilateral c and spatial sigma, Perona-Malik kappa / sigma and iterations, Gaussian sigma); the exact settings are in the `CFG` dictionary, and
every optimum of every objective is checked against the grid edge and the grid is widened by three steps and re-evaluated (up to four times) until none is on an edge or a hard limit is reached (`results/tuned_params.json`, `widen_log`; all evaluated points in `results/tuning_grid.csv`; selected values in `results/tuned_params_table.md`).

- **Widened grids:** Gaussian sigma (low side, all levels), NLM h (low side, all levels), bilateral (spatial sigma high side and colour sigma low side at several levels), Perona-Malik (kappa low and iterations both sides), TV lambda at 3 % (low side), TGV ratio at 3 % (low side).
- **TV and TGV optima for all four objectives are interior** at every noise level after widening.
- Optima that remain on a hard limit: NLM h at the weak end (0.0625 sigma = no smoothing) for `dicefix` and `contrast` at 3 %, `contrast` at 15 % and 20 %; Perona-Malik with one iteration (`dicefix` at 3 %, 15 %, 20 %) or the weakest kappa (`dice` at 15-20 %, `contrast` at 20 %); bilateral spatial sigma 8 (the upper limit, a window of 49 px) for several `dice`, `dicefix` and `contrast` settings.
  These mean "the best setting is essentially no smoothing", or a filter that already wants to be very broad.

## Results

All numbers on the 27 evaluation slices, 10 noise seeds; the std is over seeds (the evaluation slices and lesions are fixed, so it does not include slice-to-slice variation; the confidence intervals below do).
The summary table (`results/summary_table_slide.md`, `.csv`) for the fixed-threshold protocol in the white matter zone:

**9% noise** (mean +/- std over 10 noise seeds; evaluation slices only; Dice and detection with the fixed clean-image threshold in white matter + lesion)

| method | tuned_for | PSNR (dB) | SSIM | Dice (fixed T) | contrast R | small-lesion detection |
|---|---|---|---|---|---|---|
| Noisy | - | 32.898 +/- 0.008 | 0.868 +/- 0.000 | 0.743 +/- 0.005 | 0.999 +/- 0.011 | 0.671 +/- 0.037 |
| Gaussian | PSNR | 33.647 +/- 0.006 | 0.887 +/- 0.000 | 0.742 +/- 0.005 | 0.959 +/- 0.009 | 0.625 +/- 0.064 |
| Bilateral | PSNR | 34.050 +/- 0.010 | 0.929 +/- 0.000 | 0.741 +/- 0.005 | 0.977 +/- 0.012 | 0.671 +/- 0.053 |
| Perona-Malik | PSNR | 35.336 +/- 0.007 | 0.931 +/- 0.000 | 0.744 +/- 0.004 | 0.938 +/- 0.010 | 0.579 +/- 0.041 |
| NLM | PSNR | 36.069 +/- 0.010 | 0.942 +/- 0.000 | 0.741 +/- 0.004 | 0.946 +/- 0.011 | 0.589 +/- 0.056 |
| NLM | Dice (fixed T) | 35.902 +/- 0.011 | 0.944 +/- 0.000 | 0.743 +/- 0.005 | 0.986 +/- 0.011 | 0.654 +/- 0.048 |
| TV | PSNR | 35.226 +/- 0.007 | 0.936 +/- 0.000 | 0.744 +/- 0.004 | 0.917 +/- 0.009 | 0.564 +/- 0.044 |
| TV | Dice (fixed T) | 35.226 +/- 0.007 | 0.936 +/- 0.000 | 0.744 +/- 0.004 | 0.917 +/- 0.009 | 0.564 +/- 0.044 |
| TV | contrast R | 34.383 +/- 0.008 | 0.904 +/- 0.000 | 0.744 +/- 0.006 | 0.970 +/- 0.010 | 0.629 +/- 0.061 |
| TGV | PSNR | 35.635 +/- 0.007 | 0.937 +/- 0.000 | 0.741 +/- 0.005 | 0.943 +/- 0.009 | 0.586 +/- 0.045 |
| TGV | Dice (fixed T) | 35.227 +/- 0.007 | 0.936 +/- 0.000 | 0.744 +/- 0.004 | 0.917 +/- 0.009 | 0.568 +/- 0.039 |
| TGV | contrast R | 35.051 +/- 0.009 | 0.917 +/- 0.000 | 0.742 +/- 0.004 | 0.973 +/- 0.009 | 0.629 +/- 0.045 |

**20% noise** (mean +/- std over 10 noise seeds; evaluation slices only; Dice and detection with the fixed clean-image threshold in white matter + lesion)

| method | tuned_for | PSNR (dB) | SSIM | Dice (fixed T) | contrast R | small-lesion detection |
|---|---|---|---|---|---|---|
| Noisy | - | 25.792 +/- 0.007 | 0.683 +/- 0.000 | 0.714 +/- 0.006 | 1.013 +/- 0.042 | 0.675 +/- 0.074 |
| Gaussian | PSNR | 27.979 +/- 0.005 | 0.780 +/- 0.000 | 0.721 +/- 0.006 | 0.863 +/- 0.024 | 0.475 +/- 0.067 |
| Bilateral | PSNR | 27.458 +/- 0.006 | 0.775 +/- 0.000 | 0.685 +/- 0.008 | 0.769 +/- 0.024 | 0.411 +/- 0.078 |
| Perona-Malik | PSNR | 29.295 +/- 0.009 | 0.823 +/- 0.000 | 0.722 +/- 0.009 | 0.864 +/- 0.028 | 0.486 +/- 0.083 |
| NLM | PSNR | 30.684 +/- 0.006 | 0.845 +/- 0.000 | 0.683 +/- 0.006 | 0.699 +/- 0.028 | 0.279 +/- 0.058 |
| NLM | Dice (fixed T) | 30.259 +/- 0.014 | 0.849 +/- 0.000 | 0.712 +/- 0.006 | 0.843 +/- 0.036 | 0.461 +/- 0.054 |
| TV | PSNR | 29.435 +/- 0.008 | 0.825 +/- 0.000 | 0.720 +/- 0.006 | 0.843 +/- 0.029 | 0.468 +/- 0.072 |
| TV | Dice (fixed T) | 29.435 +/- 0.008 | 0.825 +/- 0.000 | 0.720 +/- 0.006 | 0.843 +/- 0.029 | 0.468 +/- 0.072 |
| TV | contrast R | 27.670 +/- 0.008 | 0.744 +/- 0.000 | 0.726 +/- 0.008 | 0.956 +/- 0.036 | 0.600 +/- 0.079 |
| TGV | PSNR | 29.853 +/- 0.008 | 0.826 +/- 0.000 | 0.724 +/- 0.008 | 0.904 +/- 0.029 | 0.518 +/- 0.083 |
| TGV | Dice (fixed T) | 29.748 +/- 0.007 | 0.821 +/- 0.000 | 0.724 +/- 0.009 | 0.904 +/- 0.029 | 0.521 +/- 0.079 |
| TGV | contrast R | 28.345 +/- 0.008 | 0.764 +/- 0.000 | 0.728 +/- 0.008 | 0.964 +/- 0.034 | 0.607 +/- 0.038 |

Tuning objective of each row is in `tuned_for` ("PSNR", "Dice (fixed T)", "contrast R, PSNR-gain >= 50%"). The Dice-tuned TV equals the PSNR-tuned TV at 9 % and 20 % (the same lambda maximises both on the tuning slices).

Figures (`figures/`): `fig1_segmentation_vs_noise_<objective>.png` (Dice, precision, recall, false-positive components vs noise for protocols a / b / c; `_brain_roi` for the full brain mask), `fig1b_contrast_retention_vs_noise.png`,
`fig2_detection_by_size_<objective>.png` (detection by lesion size at 9 % and 20 %), `fig3_dice_contrast_vs_regularization.png` and `fig3b_tradeoff_with_psnr.png` (TV and TGV for several alpha0 / alpha1, tuning slices),
`fig4_small_lesion_zoom.png` (a 15-voxel lesion: clean, noisy, NLM, TV, TGV at 9 % and 20 %), `noise_validation.png`, `sanity_overlays.png`.

### What the data show

- **PSNR / SSIM.** NLM is best in PSNR at every level under the PSNR objective (36.07 dB at 9 %, 30.68 dB at 20 %), TGV is next (35.64 / 29.85), TV third (35.23 / 29.44); the noisy image is 32.90 / 25.79 dB.
- **Dice with a fixed threshold is hardly changed by denoising.** At 3-9 % the noisy image, TV, TGV and NLM are within 0.003 (0.743-0.744 at 9 %) and no paired difference is distinguishable from 0. At 15-20 % noise TV and TGV gain 0.003-0.010 over the noisy image
  (20 %: noisy 0.714, TV 0.720, TGV 0.724). These gains are significant only for some tunings: Dice-tuned TGV at 20 % (+0.010) and contrast-tuned TV / TGV at 15-20 % (+0.004 to +0.014); PSNR-tuned TV / TGV are not significant. A PSNR-tuned NLM is *worse* than the noisy image (0.683 at 20 %, -0.031, significant).
  With the oracle threshold TV and TGV are 0.017 above the noisy image at 20 % (0.763 against 0.746, significant) and tie with each other.
- **Contrast retention drops with every PSNR-tuned smoother.** At 9 % R = 0.917 (TV), 0.943 (TGV), 0.946 (NLM), 1.00 for the noisy image; at 20 % 0.843 / 0.904 / 0.699. **TGV keeps significantly more contrast than TV** when both are tuned for PSNR
  (+0.010, +0.026, +0.047, +0.061 at 3 / 9 / 15 / 20 %). A PSNR-tuned NLM is the worst at 15-20 % (R 0.81 and 0.70) because its PSNR-optimal h is large; an NLM tuned for Dice or contrast keeps R at 0.99 (9 %).
- **Small-lesion detection is not improved by any denoiser; it is lowered.** Fixed threshold, >= 50 % criterion, small lesions (28 of them): noisy 0.67-0.69 at every level. With Dice-tuned parameters TV is at 0.61 / 0.56 / 0.49 / 0.47 and TGV at 0.65 / 0.57 / 0.49 / 0.52 (3 / 9 / 15 / 20 %),
  all differences to the noisy image are significant (-0.04 to -0.21); with the 25 % criterion the picture is the same (noisy 0.75-0.78, TV 0.70 to 0.61, TGV 0.73 to 0.65). Medium and large lesions are mostly kept (large: 1.0 everywhere; medium: noisy 0.94 at 9 %, TV 0.78, TGV 0.78, NLM 0.90, bilateral 0.94).
  Under the oracle threshold the gaps shrink (small lesions at 9 %: noisy 0.69, NLM 0.71, TV 0.67, TGV 0.68), so most of the loss is intensity (contrast) reduction that a fixed threshold turns into a miss; the oracle threshold can compensate.
  Part of the noisy image's lead is the noise inflation described in Task 0 (the clean image itself detects 0.64).
- **TGV against TV.** Dice and small-lesion detection are practically tied at every level and for every objective (Dice differences are at most 0.004 in absolute value, a few of them formally significant but negligible; small-lesion detection differences are -0.02 to +0.05, never significant;
  for all lesions at 20 %, TGV is +0.06 above TV, significant). The reliable TGV advantage is contrast retention (above) and, in the sweep (`fig3`), the possibility of strong smoothing at high R: at 9 % with alpha0 / alpha1 = 0.125 and alpha1 = 2 sigma the tuning-slice R is 0.94 at 35.6 dB, where TV with lambda = 2 sigma has R 0.67 at 29.9 dB (lambda = sigma: 0.82 at 33.5 dB; TV's own best PSNR, lambda = 0.5 sigma: 0.91 at 35.2 dB).
  The tuning picks different TGV settings for different objectives: PSNR chooses alpha0 / alpha1 = 0.25 (0.0625 at 3 %), Dice (fixed T) a larger ratio, i.e. TGV falls back towards TV when Dice is the target.
- **TGV / TV against NLM.** With PSNR-tuned parameters, TV and TGV are ahead of NLM from 15 % noise on in contrast (TGV - NLM +0.108 at 15 %, +0.205 at 20 %) and in small-lesion detection (+0.15 and +0.24, significant), tie in detection at 3-9 % (at 3 % NLM keeps slightly more contrast, TGV - NLM -0.010, significant), and NLM has the better PSNR throughout.
  With Dice-tuned parameters NLM is better than TV and TGV for small lesions at 3-9 % (TGV - NLM -0.04 and -0.09, TV - NLM -0.08 and -0.09, significant), tied at 15 %, and tied (TV) or slightly ahead of NLM at 20 % (TGV - NLM +0.06, not significant for small lesions, significant for all lesions); NLM Dice-tuned keeps the contrast at 0.99 (9 %) and 0.84 (20 %).
- **Protocol (b).** Otsu is degenerate for noisy images (see Task 3), but it shows the one clear benefit of denoising: TV, TGV and above all NLM stabilise the white matter so Otsu keeps working (parameters tuned for the fixed-threshold Dice: Dice 0.39-0.40 at 9 % for NLM, TV, TGV vs 0.33 for the noisy image; at 20 %: 0.39 NLM, 0.31 TGV, 0.30 TV, 0.08 noisy).

Answer to the question: **under fair thresholds and Dice-tuned parameters neither TV nor TGV preserves small lesions better than the noisy image at any of the four noise levels**, and neither beats NLM except at 20 % noise (and at 15-20 % when NLM is tuned for PSNR, which makes NLM over-smooth);
TGV and TV are indistinguishable on small-lesion detection and Dice, TGV preserves contrast better (significant, 0.01-0.06). Their benefit is cleaner images (PSNR, false-positive components: at 20 % 2.8-3.1 for TV / TGV against 4.4 for the noisy image) and, at 15-20 % noise, a small gain of Dice.

## Statistics

`results/paired_comparisons.csv` has all 1152 comparisons (4 noise levels x 4 tuning objectives x 6 pairs x 12 metrics) with the mean difference and a 95 % percentile bootstrap CI (5000 resamples, seed 1):
Dice - bootstrap over the 27 evaluation slices of the seed-averaged differences (the `naive_*` columns resample the 270 (slice, seed) units and are narrower; slices are the independent unit, so I use the first), contrast R and detection - bootstrap over the lesions (44; 28 small),
detection differences are paired per lesion over the seeds. A difference is called significant if its CI excludes 0. **No multiplicity correction was applied**: 556 of the 1152 CIs exclude 0, and about 5 % of them would do so by chance if every difference were 0,
so I rely on differences that are large, repeated over noise levels and consistent between objectives. The tables below give the main comparisons (A - B, positive = A larger; the seed std is in the summary table):


**parameters tuned for `psnr` - Dice (fixed, wm)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | +0.001 [-0.001, +0.003] | -0.001 [-0.003, +0.002] | -0.000 [-0.001, +0.000] | -0.002 [-0.003, +0.000] | +0.001 [-0.001, +0.003] | -0.000 [-0.003, +0.002] |
| 9% | +0.000 [-0.004, +0.005] | -0.002 [-0.007, +0.004] | -0.002 [-0.008, +0.003] | -0.002 [-0.006, +0.002] | +0.003 [-0.002, +0.007] | +0.000 [-0.004, +0.005] |
| 15% | +0.003 [-0.005, +0.011] | +0.004 [-0.003, +0.012] | -0.012 [-0.023, -0.003]* | +0.001 [-0.004, +0.006] | +0.015 [+0.009, +0.022]* | +0.016 [+0.008, +0.026]* |
| 20% | +0.006 [-0.004, +0.016] | +0.010 [-0.000, +0.020] | -0.031 [-0.057, -0.008]* | +0.004 [-0.002, +0.010] | +0.037 [+0.018, +0.059]* | +0.041 [+0.019, +0.067]* |

**parameters tuned for `psnr` - contrast R** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.020 [-0.024, -0.017]* | -0.010 [-0.012, -0.008]* | -0.000 [-0.001, +0.001] | +0.010 [+0.008, +0.012]* | -0.020 [-0.023, -0.017]* | -0.010 [-0.012, -0.008]* |
| 9% | -0.082 [-0.097, -0.068]* | -0.057 [-0.068, -0.045]* | -0.054 [-0.077, -0.032]* | +0.026 [+0.019, +0.032]* | -0.029 [-0.044, -0.012]* | -0.003 [-0.019, +0.015] |
| 15% | -0.133 [-0.156, -0.109]* | -0.086 [-0.106, -0.065]* | -0.193 [-0.257, -0.135]* | +0.047 [+0.038, +0.057]* | +0.060 [+0.021, +0.105]* | +0.108 [+0.064, +0.154]* |
| 20% | -0.169 [-0.199, -0.139]* | -0.109 [-0.132, -0.084]* | -0.314 [-0.392, -0.238]* | +0.061 [+0.050, +0.071]* | +0.145 [+0.095, +0.198]* | +0.205 [+0.149, +0.265]* |

**parameters tuned for `psnr` - detection 50% (fixed, wm, small)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.018 [-0.036, -0.004]* | -0.021 [-0.057, +0.004] | +0.000 [+0.000, +0.000] | -0.004 [-0.032, +0.014] | -0.018 [-0.036, -0.004]* | -0.021 [-0.057, +0.004] |
| 9% | -0.107 [-0.179, -0.046]* | -0.086 [-0.146, -0.032]* | -0.082 [-0.150, -0.021]* | +0.021 [-0.029, +0.082] | -0.025 [-0.104, +0.050] | -0.004 [-0.071, +0.064] |
| 15% | -0.182 [-0.279, -0.089]* | -0.146 [-0.250, -0.050]* | -0.296 [-0.429, -0.171]* | +0.036 [-0.018, +0.096] | +0.114 [+0.025, +0.214]* | +0.150 [+0.050, +0.261]* |
| 20% | -0.207 [-0.271, -0.150]* | -0.157 [-0.218, -0.100]* | -0.396 [-0.507, -0.289]* | +0.050 [-0.004, +0.104] | +0.189 [+0.114, +0.271]* | +0.239 [+0.150, +0.339]* |

**parameters tuned for `psnr` - detection 50% (fixed, wm, all)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.018 [-0.036, -0.005]* | -0.016 [-0.039, +0.000] | +0.000 [+0.000, +0.000] | +0.002 [-0.016, +0.018] | -0.018 [-0.039, -0.005]* | -0.016 [-0.041, +0.000] |
| 9% | -0.093 [-0.145, -0.048]* | -0.061 [-0.105, -0.027]* | -0.070 [-0.118, -0.030]* | +0.032 [-0.005, +0.075] | -0.023 [-0.075, +0.025] | +0.009 [-0.036, +0.057] |
| 15% | -0.145 [-0.214, -0.080]* | -0.118 [-0.191, -0.055]* | -0.248 [-0.352, -0.150]* | +0.027 [-0.011, +0.068] | +0.102 [+0.036, +0.175]* | +0.130 [+0.055, +0.216]* |
| 20% | -0.193 [-0.255, -0.136]* | -0.134 [-0.184, -0.089]* | -0.368 [-0.466, -0.268]* | +0.059 [+0.018, +0.102]* | +0.175 [+0.114, +0.241]* | +0.234 [+0.155, +0.318]* |

**parameters tuned for `dicefix` - Dice (fixed, wm)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | +0.001 [-0.003, +0.005] | +0.001 [-0.002, +0.004] | -0.000 [-0.000, +0.000] | -0.000 [-0.002, +0.002] | +0.001 [-0.003, +0.005] | +0.001 [-0.002, +0.003] |
| 9% | +0.000 [-0.004, +0.005] | +0.001 [-0.004, +0.005] | -0.000 [-0.004, +0.003] | +0.000 [+0.000, +0.000] | +0.001 [-0.004, +0.005] | +0.001 [-0.004, +0.005] |
| 15% | +0.003 [-0.005, +0.011] | +0.003 [-0.005, +0.012] | +0.000 [-0.006, +0.006] | +0.000 [-0.002, +0.002] | +0.003 [-0.004, +0.009] | +0.003 [-0.003, +0.010] |
| 20% | +0.006 [-0.004, +0.016] | +0.010 [+0.000, +0.020]* | -0.002 [-0.012, +0.007] | +0.004 [-0.001, +0.009] | +0.008 [+0.002, +0.014]* | +0.012 [+0.004, +0.020]* |

**parameters tuned for `dicefix` - contrast R** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.040 [-0.047, -0.033]* | -0.028 [-0.033, -0.023]* | +0.000 [-0.000, +0.001] | +0.011 [+0.009, +0.014]* | -0.040 [-0.047, -0.033]* | -0.028 [-0.033, -0.023]* |
| 9% | -0.082 [-0.097, -0.068]* | -0.082 [-0.096, -0.068]* | -0.013 [-0.021, -0.006]* | +0.000 [+0.000, +0.001]* | -0.069 [-0.081, -0.057]* | -0.069 [-0.080, -0.057]* |
| 15% | -0.133 [-0.157, -0.108]* | -0.132 [-0.156, -0.108]* | -0.083 [-0.117, -0.051]* | +0.001 [-0.003, +0.004] | -0.050 [-0.072, -0.027]* | -0.050 [-0.071, -0.028]* |
| 20% | -0.169 [-0.199, -0.139]* | -0.109 [-0.132, -0.085]* | -0.169 [-0.224, -0.117]* | +0.061 [+0.050, +0.071]* | +0.000 [-0.031, +0.033] | +0.061 [+0.027, +0.099]* |

**parameters tuned for `dicefix` - detection 50% (fixed, wm, small)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.075 [-0.157, -0.014]* | -0.043 [-0.093, -0.004]* | +0.000 [+0.000, +0.000] | +0.032 [+0.000, +0.089] | -0.075 [-0.157, -0.014]* | -0.043 [-0.089, -0.004]* |
| 9% | -0.107 [-0.175, -0.046]* | -0.104 [-0.164, -0.046]* | -0.018 [-0.039, -0.004]* | +0.004 [+0.000, +0.011] | -0.089 [-0.154, -0.036]* | -0.086 [-0.150, -0.032]* |
| 15% | -0.182 [-0.275, -0.089]* | -0.182 [-0.282, -0.086]* | -0.111 [-0.186, -0.046]* | -0.000 [-0.029, +0.021] | -0.071 [-0.161, +0.007] | -0.071 [-0.161, +0.014] |
| 20% | -0.207 [-0.271, -0.146]* | -0.154 [-0.218, -0.093]* | -0.214 [-0.304, -0.136]* | +0.054 [-0.000, +0.107] | +0.007 [-0.054, +0.071] | +0.061 [-0.014, +0.143] |

**parameters tuned for `dicefix` - detection 50% (fixed, wm, all)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.059 [-0.116, -0.011]* | -0.036 [-0.073, -0.009]* | +0.000 [+0.000, +0.000] | +0.023 [+0.000, +0.059] | -0.059 [-0.118, -0.011]* | -0.036 [-0.070, -0.009]* |
| 9% | -0.093 [-0.145, -0.050]* | -0.091 [-0.139, -0.048]* | -0.018 [-0.034, -0.005]* | +0.002 [+0.000, +0.007] | -0.075 [-0.120, -0.036]* | -0.073 [-0.118, -0.034]* |
| 15% | -0.145 [-0.214, -0.080]* | -0.148 [-0.220, -0.080]* | -0.105 [-0.161, -0.052]* | -0.002 [-0.020, +0.011] | -0.041 [-0.102, +0.018] | -0.043 [-0.107, +0.018] |
| 20% | -0.193 [-0.257, -0.134]* | -0.132 [-0.182, -0.084]* | -0.198 [-0.275, -0.127]* | +0.061 [+0.023, +0.102]* | +0.005 [-0.039, +0.050] | +0.066 [+0.007, +0.130]* |

**parameters tuned for `contrast` - Dice (fixed, wm)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | +0.001 [-0.001, +0.002] | -0.000 [-0.002, +0.001] | -0.000 [-0.000, +0.000] | -0.001 [-0.002, +0.000] | +0.001 [-0.000, +0.002] | -0.000 [-0.002, +0.001] |
| 9% | +0.000 [-0.002, +0.003] | -0.001 [-0.004, +0.002] | -0.000 [-0.001, +0.001] | -0.001 [-0.004, +0.001] | +0.001 [-0.002, +0.003] | -0.001 [-0.003, +0.002] |
| 15% | +0.004 [+0.001, +0.008]* | +0.005 [+0.000, +0.011]* | +0.001 [-0.000, +0.004] | +0.001 [-0.002, +0.004] | +0.003 [-0.000, +0.006] | +0.004 [-0.001, +0.009] |
| 20% | +0.012 [+0.008, +0.016]* | +0.014 [+0.009, +0.020]* | +0.002 [-0.002, +0.006] | +0.002 [-0.000, +0.005] | +0.010 [+0.006, +0.014]* | +0.012 [+0.007, +0.017]* |

**parameters tuned for `contrast` - contrast R** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.007 [-0.008, -0.006]* | -0.005 [-0.006, -0.004]* | +0.000 [-0.000, +0.001] | +0.002 [+0.002, +0.003]* | -0.007 [-0.008, -0.006]* | -0.005 [-0.006, -0.004]* |
| 9% | -0.029 [-0.034, -0.024]* | -0.026 [-0.032, -0.021]* | -0.001 [-0.004, +0.001] | +0.002 [+0.000, +0.005]* | -0.027 [-0.033, -0.022]* | -0.025 [-0.031, -0.020]* |
| 15% | -0.046 [-0.054, -0.037]* | -0.038 [-0.048, -0.028]* | -0.010 [-0.019, -0.004]* | +0.008 [+0.003, +0.012]* | -0.036 [-0.044, -0.027]* | -0.028 [-0.038, -0.018]* |
| 20% | -0.057 [-0.067, -0.047]* | -0.049 [-0.059, -0.038]* | -0.034 [-0.053, -0.018]* | +0.008 [+0.004, +0.012]* | -0.022 [-0.035, -0.007]* | -0.014 [-0.027, -0.000]* |

**parameters tuned for `contrast` - detection 50% (fixed, wm, small)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.011 [-0.025, +0.000] | -0.007 [-0.018, +0.000] | +0.000 [+0.000, +0.000] | +0.004 [+0.000, +0.011] | -0.011 [-0.025, +0.000] | -0.007 [-0.018, +0.000] |
| 9% | -0.043 [-0.082, -0.011]* | -0.043 [-0.082, -0.011]* | -0.007 [-0.018, +0.000] | +0.000 [-0.036, +0.043] | -0.036 [-0.075, +0.000] | -0.036 [-0.075, +0.000] |
| 15% | -0.039 [-0.071, -0.011]* | -0.061 [-0.129, -0.007]* | -0.004 [-0.021, +0.011] | -0.021 [-0.075, +0.025] | -0.036 [-0.064, -0.007]* | -0.057 [-0.125, +0.000] |
| 20% | -0.075 [-0.107, -0.046]* | -0.068 [-0.104, -0.036]* | -0.043 [-0.071, -0.018]* | +0.007 [-0.021, +0.036] | -0.032 [-0.061, -0.004]* | -0.025 [-0.057, +0.011] |

**parameters tuned for `contrast` - detection 50% (fixed, wm, all)** (difference A - B, 95% bootstrap CI; * = CI excludes 0)

| noise | TV - Noisy | TGV - Noisy | NLM - Noisy | TGV - TV | TV - NLM | TGV - NLM |
|---|---|---|---|---|---|---|
| 3% | -0.007 [-0.016, +0.000] | -0.005 [-0.011, +0.000] | +0.000 [+0.000, +0.000] | +0.002 [+0.000, +0.007] | -0.007 [-0.014, +0.000] | -0.005 [-0.011, +0.000] |
| 9% | -0.032 [-0.059, -0.009]* | -0.030 [-0.055, -0.009]* | -0.002 [-0.009, +0.005] | +0.002 [-0.020, +0.027] | -0.030 [-0.057, -0.005]* | -0.027 [-0.055, -0.002]* |
| 15% | -0.034 [-0.057, -0.011]* | -0.048 [-0.091, -0.011]* | -0.002 [-0.011, +0.009] | -0.014 [-0.048, +0.018] | -0.032 [-0.055, -0.011]* | -0.045 [-0.091, -0.007]* |
| 20% | -0.061 [-0.089, -0.039]* | -0.055 [-0.082, -0.030]* | -0.041 [-0.066, -0.020]* | +0.007 [-0.014, +0.027] | -0.020 [-0.043, +0.000] | -0.014 [-0.041, +0.016] |

The pairs not shown (e.g. the other protocols, the 25 % detection criterion, the oracle protocol) are in the CSV.

## Sanity checks (`results/sanity_checks.txt`)

- clean image with the oracle threshold: Dice 0.791 (tuning slices) / 0.786 (evaluation slices) in the white matter zone (0.036 / 0.035 in the full brain mask) - these are the segmentation reference values; fixed T gives pooled Dice 0.802 / 0.796;
- my TV matches `denoise_tv_chambolle` (max |diff| 1.9e-4, 2.2e-4, 7.8e-4 at lambda 0.03, 0.06, 0.1); the TV iterations here are the first experiment's (400 for the denoising, 10000 for the check);
- re-running one (level, seed, slice) task gives identical arrays and equals the stored evaluation rows; fixed seeds are used for the noise;
- tuning and evaluation slices are disjoint, tuning seeds (100, 101) are disjoint from evaluation seeds (0-9), `eval_slice.csv.gz` contains only evaluation slices;
- spot check of three lesion overlays (large, medium, small lesion slices) in `figures/sanity_overlays.png`: the mask contour follows the bright lesions and the fixed segmentation covers them.

## Limitations

- Synthetic phantom with one lesion severity (moderate); the noise is white Rician after validation against the downloaded volumes, not scanner noise; no bias field.
- Threshold segmentation in a zone defined from the labels (white matter + lesion): periventricular lesions and CSF-adjacent lesions are hard for any threshold (the oracle Dice is only about 0.79), and the brain-mask version of the protocols is uninformative.
- Bias correction uses a background sigma estimate; raw and corrected images differ little for these noise levels.
- Statistics: 27 evaluation slices and 44 lesions (28 small) from one phantom; the seed std does not include anatomical variability, the bootstrap CIs do; the lesion-level detection CIs are wide for the 7 medium lesions; no multiplicity correction.
- Tuning is oracle-style (clean reference, ground-truth labels for the Dice objectives) on separate slices and seeds, so it measures the best a tuned method can do, not what a blind user would get. Some optima remain on hard limits (identity-like smoothing for NLM / Perona-Malik, the widest bilateral window).
- "Detection" with a coverage criterion rewards noise slightly (noisy 0.67 vs clean 0.64 for small lesions), so the noisy baseline is somewhat favoured on that metric.
- The Otsu protocol is degenerate on this region; the Dice (Otsu) objective and the figures (b) should be read as such.

## Files

`code/run_followup.py` (config + stages), `code/fu_lib.py` (functions); `results/`: `split_and_thresholds.json`, `fixed_thresholds.json`, `noise_validation.csv`, `noise_calibration.json`, `task0_ceiling_diagnosis.csv`, `tuning_grid.csv`, `tuned_params.json`, `tuned_params_table.md`,
`eval_slice.csv.gz`, `eval_lesion.csv.gz`, `eval_R.csv.gz`, `metrics_by_seed.csv`, `summary_metrics.csv`, `paired_comparisons.csv`, `key_comparisons.md`, `summary_table_slide.md|csv`, `sanity_checks.txt`, logs. Run time on 24 cores: tuning about 1.2 h, evaluation about 20 min, statistics and figures a few minutes.
