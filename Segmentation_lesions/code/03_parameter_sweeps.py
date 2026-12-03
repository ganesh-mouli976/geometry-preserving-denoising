"""Step 3: sensitivity to the regularisation parameters (lambda for TV, alpha1 / alpha0 for TGV).

Bias-corrected input, same slices. lambda = c * sigma, alpha1 = c * sigma, alpha0 = ratio * alpha1.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as C
import protocol as P
from common import load_context, metrics_for
from src import utils


def run_level(level):
    slices, ctx = load_context()
    s = float(np.mean([utils.estimate_sigma_background(ctx[k]["noisy"][level], ctx[k]["bg"]) for k in slices]))
    inp = {k: utils.rician_bias_correct(ctx[k]["noisy"][level], s) for k in slices}
    tv_rows, tgv_rows = [], []
    for c in C.SWEEP_TV_C:
        for k in slices:
            row, _ = metrics_for(P.tv_fn(inp[k], c * s), k, ctx)
            tv_rows.append(dict(level=level, c=c, lam=c * s, slice=k, **row))
    if level in C.SWEEP_TGV_LEVELS:
        for c in C.SWEEP_TGV_C:
            for r in C.SWEEP_TGV_RATIO:
                for k in slices:
                    row, _ = metrics_for(P.tgv_fn(inp[k], c * s, r * c * s), k, ctx)
                    tgv_rows.append(dict(level=level, c=c, ratio=r, alpha1=c * s, alpha0=r * c * s, slice=k, **row))
    print("level", level, "done", flush=True)
    return tv_rows, tgv_rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(run_level, C.NOISE_LEVELS))
    pd.DataFrame([r for o in outs for r in o[0]]).to_csv(C.RESULTS / "sweep_tv.csv", index=False)
    pd.DataFrame([r for o in outs for r in o[1]]).to_csv(C.RESULTS / "sweep_tgv.csv", index=False)
