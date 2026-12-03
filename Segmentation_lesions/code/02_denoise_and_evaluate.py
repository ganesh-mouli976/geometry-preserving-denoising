"""Step 2: denoise the selected slices at every noise level, tune parameters, compute all metrics.

Protocol = healthy-brain experiments: per method and noise level the parameters are the ones with the
best mean whole-slice PSNR against the clean slice (lesion metrics are never used for selection).
Every method is run on the raw magnitude image and on the bias-corrected image (Rician, sigma from the
background), as in notebook 07.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as C
import lesion_utils as L
import protocol as P
from common import load_context, metrics_for
from src import utils

np.random.seed(C.SEED)


def run_level(level):
    slices, ctx = load_context()
    sig = {k: utils.estimate_sigma_background(ctx[k]["noisy"][level], ctx[k]["bg"]) for k in slices}
    s = float(np.mean(list(sig.values())))
    inputs = {"raw": {k: ctx[k]["noisy"][level] for k in slices},
              "biascorr": {k: utils.rician_bias_correct(ctx[k]["noisy"][level], s) for k in slices}}

    slice_rows, lesion_rows, best_params, images = [], [], {}, {}

    def record(variant, method, imgs, params):
        for k in slices:
            row, les = metrics_for(imgs[k], k, ctx)
            slice_rows.append(dict(level=level, variant=variant, method=method, slice=k,
                                   params=json.dumps(params), **row))
            for r in les:
                lesion_rows.append(dict(level=level, variant=variant, method=method, slice=k, **r))
            images[f"{level}|{variant}|{method}|{k}"] = imgs[k].astype(np.float32)

    for variant, inp in inputs.items():
        record(variant, "Noisy", inp, {})
        for name, (fn, grid) in P.grids(s).items():
            best = None
            for params in grid:
                outs = {k: fn(inp[k], **params) for k in slices}
                mean_psnr = np.mean([utils.psnr(ctx[k]["ref"], outs[k]) for k in slices])
                if best is None or mean_psnr > best[0]:
                    best = (mean_psnr, params, outs)
            best_params[f"{variant}|{name}"] = {kk: float(vv) for kk, vv in best[1].items()}
            record(variant, name, best[2], best[1])
        print("level", level, variant, "done", flush=True)
    return level, s, slice_rows, lesion_rows, best_params, images


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(run_level, C.NOISE_LEVELS))

    srows, lrows, bp, sig, imgs = [], [], {}, [], {}
    for level, s, a, b, c, d in outs:
        srows += a; lrows += b; bp[str(level)] = c; sig.append(dict(level=level, sigma_est=s)); imgs.update(d)
    pd.DataFrame(srows).to_csv(C.RESULTS / "slice_metrics.csv", index=False)
    pd.DataFrame(lrows).to_csv(C.RESULTS / "lesion_metrics.csv", index=False)
    pd.DataFrame(sig).to_csv(C.RESULTS / "sigma_estimates.csv", index=False)
    json.dump(bp, open(C.RESULTS / "best_params.json", "w"), indent=1)
    np.savez_compressed(C.RESULTS / "restored.npz", **imgs)

    # ---- runtime, measured serially (level 7%, bias corrected input, first slice, best of 3)
    slices, ctx = load_context()
    k = slices[0]
    s = [x["sigma_est"] for x in sig if x["level"] == 7][0]
    f = utils.rician_bias_correct(ctx[k]["noisy"][7], s)
    rt = []
    for name, (fn, _) in P.grids(s).items():
        p = bp["7"][f"biascorr|{name}"]
        p = {kk: (int(vv) if kk in ("size", "n_iter") else vv) for kk, vv in p.items()}
        t = min(utils.timed(fn, f, **p)[1] for _ in range(3))
        rt.append(dict(method=name, seconds=t))
    pd.DataFrame(rt).to_csv(C.RESULTS / "runtime.csv", index=False)
    print("total", round(time.time() - t0), "s")
