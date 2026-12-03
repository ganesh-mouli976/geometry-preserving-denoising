"""Slice context shared by the evaluation scripts."""
import json
import numpy as np

import config as C
import lesion_utils as L


def load_context():
    info = json.load(open(C.RESULTS / "slices.json"))
    pm = np.load(C.RESULTS / "proxy_mask.npz")
    slices = info["slices"]
    vols = {p: L.load_volume(p) for p in [0] + C.NOISE_LEVELS}
    ctx = {}
    for k in slices:
        ref = vols[0][k]
        ctx[k] = dict(ref=ref, mask=pm["mask"][k], zone=pm["zone"][k], roi_wide=pm["roi_wide"][k],
                      brain=pm["brain"][k], bg=ref < C.BG_THRESH,
                      noisy={p: vols[p][k] for p in C.NOISE_LEVELS})
    return slices, ctx


def metrics_for(u, k, ctx):
    c = ctx[k]
    return L.slice_metrics(u, c["ref"], c["mask"], c["zone"], c["roi_wide"], c["brain"])
