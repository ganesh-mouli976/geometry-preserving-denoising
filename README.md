# Geometry-Preserving Medical Image Denoising Using Variational Regularization

E9 241 Digital Image Processing, IISc Bengaluru.

Classical filters, TV (ROF) and second-order TGV for denoising BrainWeb MRI and a synthetic phantom, compared on
PSNR / SSIM and on geometry (boundary F1, Chamfer distance of Canny contours, thin lines, staircasing).

## Layout

```
data/        brainweb_{0,1,3,7,9}.mnc.gz   (not tracked, see below)
src/
  utils.py       data loading, noise models, metrics, Canny contours, phantom
  baselines.py   mean, Gaussian, median, bilateral, NLM, Perona-Malik
  tv.py          ROF with Chambolle's projection algorithm
  tgv.py         TGV^2 with the Chambolle-Pock primal-dual algorithm
notebooks/
  01_data_and_metrics       data, noise, metric sanity checks
  02_baselines              classical filters and their parameter sweeps
  03_tv_rof                 TV solver, check against scikit-image, lambda study
  04_tgv                    TGV solver, operator checks, TV vs TGV
  05_gaussian_comparison    all methods, 4 Gaussian noise levels, tuned parameters, timing
  06_geometry_analysis      phantom: trade-off curves, contours, thin lines, staircasing, failure cases
  07_rician_noise           BrainWeb Rician volumes, with / without bias correction
results/     csv tables, tuned parameters, figures
Segmentation_lesions/   extension: MS lesions on BrainWeb T2 (own README, code/, results/, figures/)
slides/      presentation (Beamer source and PDF)
```

Run the notebooks in order (05 writes the tuned parameters that 06 reads). `03` and `04` write `src/tv.py` and
`src/tgv.py` from their first cell.

## Data

Download from [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/selection_normal.html): T1, 1 mm, RF 0%,
noise 0 / 1 / 3 / 7 / 9 %, MINC gzip, and save as `data/brainweb_<noise>.mnc.gz`. The 0% volume is the clean
reference; axial slice 90 is used. Gaussian noise is added to it; the 1-9% volumes are the Rician experiment.

## Setup

```
pip install -r requirements.txt
cd notebooks && jupyter lab
```

Seeds are fixed (`utils.SEED`), so the tables are reproducible.

## MS-lesion extension

`Segmentation_lesions/` applies the same methods and protocol to BrainWeb T2 volumes with simulated MS lesions
(`brainweb_msl_{0,1,3,7,9}.mnc.gz`) and scores them against the simulator's true lesion labels
(`phantom_1.0mm_msles2_crisp.mnc.gz`, label 10; same download page, custom MS-lesion simulation; not tracked). It measures lesion
Dice, contrast retention, detection by lesion size and contour displacement, and runs sensitivity sweeps. Run
`python code/run_all.py` from that folder (about 6 minutes); see its README for results and limitations.

A follow-up experiment is in `Segmentation_lesions/followup/` (own README): synthetic Rician noise at 3 / 9 / 15 / 20 %
over 10 seeds, tuning and evaluation on separate slices, three threshold protocols, Dice-, PSNR- and contrast-tuned
parameters, and paired bootstrap confidence intervals. It tests whether TV / TGV preserve small lesions better than NLM
or the noisy image (they do not). Run `python code/run_followup.py` from that folder; see its README for details.

## What is implemented and what is borrowed

- Written by me: the TV solver (`src/tv.py`), the TGV^2 solver (`src/tgv.py`), Perona-Malik, the noise models and
  Rician bias correction, the metrics wrappers, Canny-contour F1 / Chamfer evaluation, the phantom, parameter search,
  and the lesion pipeline.
- Library calls: mean / Gaussian / median (SciPy), bilateral and NLM (scikit-image), SSIM and Canny (scikit-image),
  MINC reading (nibabel). `skimage.restoration.denoise_tv_chambolle` is used only to check my TV solver.
- Data: BrainWeb simulated MRI.

## Notes on the protocol

- Images are scaled by the maximum of the clean volume, so intensities are about [0, 1].
- Parameters of every method are chosen per noise level by best PSNR against the clean image (oracle tuning).
- Contours: one fixed Canny setting (`utils.CANNY`) for every image. Boundary F1 uses a 2 px tolerance. Ground truth
  is Canny of the clean slice (brain) or the exact boundary (phantom).
- TV is checked against `skimage.restoration.denoise_tv_chambolle`; TGV operators pass an adjoint test.

## References

- Rudin, Osher, Fatemi, [Nonlinear total variation based noise removal algorithms](https://doi.org/10.1016/0167-2789(92)90242-F), 1992
- Chambolle, [An algorithm for total variation minimization and applications](https://doi.org/10.1023/B:JMIV.0000011325.36760.1e), 2004
- Bredies, Kunisch, Pock, [Total generalized variation](https://doi.org/10.1137/090769521), 2010
- Chambolle, Pock, [A first-order primal-dual algorithm for convex problems with applications to imaging](https://doi.org/10.1007/s10851-010-0251-1), 2011
- Knoll et al., [Second order total generalized variation (TGV) for MRI](https://doi.org/10.1002/mrm.22595), 2011
- Kwan, Evans, Pike, MRI simulation-based evaluation of image-processing algorithms, IEEE TMI 1999 (BrainWeb)
