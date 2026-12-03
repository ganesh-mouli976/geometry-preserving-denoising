"""Follow-up lesion experiment: synthetic Rician noise with many seeds, 54 lesion slices (tuning / evaluation split),
three threshold protocols, tuning against several objectives, statistics.

    python run_followup.py [stage ...]     stages: prep task0 noise tune eval stats figures sanity   (default: all)

Everything new is written to followup/results and followup/figures. Earlier code, results and figures are only read.
"""
# ============================================================ CONFIG
CFG = dict(
    levels=[3, 9, 15, 20],                 # noise percent (x mean white-matter intensity of the clean image)
    seeds_eval=list(range(10)),            # evaluation noise seeds
    seeds_tune=[100, 101],                 # tuning noise seeds (different from the evaluation seeds)
    min_voxels=15,                         # use axial slices with at least this many lesion voxels
    size_bins=(20, 100),                   # lesion size (3D voxels): small < 20, medium 20-100, large > 100
    brain_labels=[1, 2, 3, 8, 10],         # CSF, grey, white, glial, lesion
    detect_fracs=(0.5, 0.25),              # lesion detected if segmentation covers >= this fraction of its voxels
    contrast_frac=0.5,                     # objective (iii): keep >= this fraction of the best PSNR gain over the noisy image
    max_widen=4, widen_step=3,             # grid widening when an optimum sits on a grid edge
    workers=24,
    boot=5000, boot_seed=1,
    # grids: value = start * factor**k, k in [init_lo, init_hi]; "hard" = value limits for widening
    grids={
        "TV":           dict(axes=dict(c=(0.125, 2 ** .5)), init=dict(c=(0, 12)), hard=dict(c=(0.0156, 64))),
        "TGV":          dict(axes=dict(c=(0.125, 2.0), r=(0.0625, 2.0)), init=dict(c=(0, 6), r=(0, 7)),
                             hard=dict(c=(0.0156, 32), r=(0.0039, 16))),
        "NLM":          dict(axes=dict(h=(0.25, 2 ** .5)), init=dict(h=(0, 9)), hard=dict(h=(0.0625, 16))),
        "Bilateral":    dict(axes=dict(c=(0.5, 2.0), sp=(1.0, 2 ** .5)), init=dict(c=(0, 5), sp=(0, 4)),
                             hard=dict(c=(0.125, 64), sp=(0.5, 8))),
        "Perona-Malik": dict(axes=dict(c=(1.0, 2.0), n=(5.0, 2.0)), init=dict(c=(0, 4), n=(0, 4)),
                             hard=dict(c=(0.25, 64), n=(1, 640))),
        "Gaussian":     dict(axes=dict(s=(0.4, 2 ** .5)), init=dict(s=(0, 8)), hard=dict(s=(0.2, 12))),
    },
    tuned_methods=["Gaussian", "NLM", "Bilateral", "Perona-Malik", "TV", "TGV"],
    objectives=["psnr", "dice", "dicefix", "contrast"],
)
# ============================================================ END CONFIG

import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import fu_lib as F
from fu_lib import CTX, RES, FIGS, ROIS, PROTOS, L, OLD, utils

OBJ_NAME = dict(psnr="PSNR", dice="Dice (Otsu)", dicefix="Dice (fixed T)", contrast="contrast R, PSNR-gain >= 50%")


def run_pool(fn, tasks):
    t0 = time.time()
    with ProcessPoolExecutor(CFG["workers"], mp_context=mp.get_context("fork")) as ex:
        out = list(ex.map(fn, tasks, chunksize=1))
    print(f"   {len(tasks)} tasks in {time.time() - t0:.0f} s", flush=True)
    return out


def dice_of(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


# ============================================================ prep: slice split, fixed thresholds
def stage_prep():
    clean, grid, out = CTX["clean"], np.arange(0.10, 1.2, 0.005), {}
    for rn in ROIS:
        d = []
        for T in grid:
            tp = fp = fn = 0
            for z in CTX["tune"]:
                s, m = (clean[z] > T) & CTX["rois"][rn][z], CTX["mask"][z]
                tp += (s & m).sum(); fp += (s & ~m).sum(); fn += (~s & m).sum()
            d.append(2 * tp / (2 * tp + fp + fn))
        out[rn] = float(grid[int(np.argmax(d))])
        out[rn + "_clean_dice_on_tuning_slices"] = float(max(d))
    json.dump(out, open(RES / "fixed_thresholds.json", "w"), indent=1)
    CTX["T_fixed"] = out
    nl_t, nl_e = F.lesion_voxels(CTX["tune"]), F.lesion_voxels(CTX["evals"])
    sb = CTX["size_bin"]
    split = dict(tune_slices=[int(z) for z in CTX["tune"]], eval_slices=[int(z) for z in CTX["evals"]],
                 n_lesions_total=int(CTX["nles"]), size_bins_small_lt=CFG["size_bins"][0], size_bins_large_gt=CFG["size_bins"][1],
                 lesions_per_bin_total=[int((sb == i).sum()) for i in range(3)],
                 lesions_touching_tune=[int(((nl_t > 0) & (sb == i)).sum()) for i in range(3)],
                 lesions_touching_eval=[int(((nl_e > 0) & (sb == i)).sum()) for i in range(3)],
                 lesion_voxels_tune=int(nl_t.sum()), lesion_voxels_eval=int(nl_e.sum()), fixed_thresholds=out)
    json.dump(split, open(RES / "split_and_thresholds.json", "w"), indent=1)
    print(json.dumps(split))


# ============================================================ noise validation (Task 1)
def stage_noise():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    clean, lab = CTX["clean"], CTX["lab"]
    wm = ndi.binary_erosion(lab == 3, iterations=2)
    bg = ndi.binary_erosion((lab == 0) & (clean < OLD.BG_THRESH), iterations=3)
    les = CTX["mask"]
    levels = [1, 3, 7, 9]
    dl = {p: L.load_volume(p) for p in levels}

    def stats_of(vol):
        r = vol - clean
        return dict(wm_std=r[wm].std(), wm_mean=r[wm].mean(), les_std=r[les].std(), bg_mean=vol[bg].mean(), bg_std=vol[bg].std())

    def synth(p, scale):
        rng = np.random.default_rng([0, p, 12345])
        return F.rician(clean, p / 100 * CTX["sigma_unit"] * scale, rng)

    rows = []
    for p in levels:
        d, s = stats_of(dl[p]), stats_of(synth(p, 1.0))
        rows.append(dict(level=p, **{f"dl_{k}": v for k, v in d.items()}, **{f"syn1_{k}": v for k, v in s.items()}))
    t = pd.DataFrame(rows)
    scale = float((t.dl_wm_std * t.syn1_wm_std).sum() / (t.syn1_wm_std ** 2).sum())      # least-squares fit of WM std
    ratios = (t.dl_wm_std / t.syn1_wm_std).tolist()
    keep = abs(scale - 1) < 0.03
    final = 1.0 if keep else scale
    print(f"WM-std ratio downloaded / synthetic(scale 1) per level: {np.round(ratios, 3)}  LS scale {scale:.3f} -> using {final:.3f}")
    rows2 = []
    for p in levels:
        d, s = stats_of(dl[p]), stats_of(synth(p, final))
        ks_wm = stats.ks_2samp((dl[p] - clean)[wm][::7], (synth(p, final) - clean)[wm][::7])
        ks_bg = stats.ks_2samp(dl[p][bg][::7], synth(p, final)[bg][::7])
        rows2.append(dict(level=p, **{f"downloaded_{k}": v for k, v in d.items()}, **{f"synthetic_{k}": v for k, v in s.items()},
                          ks_wm_stat=ks_wm.statistic, ks_bg_stat=ks_bg.statistic,
                          sigma_nominal=p / 100 * CTX["sigma_unit"] * final))
    out = pd.DataFrame(rows2)
    out.to_csv(RES / "noise_validation.csv", index=False)
    json.dump(dict(scale=final, fitted_scale=scale, wm_std_ratio_per_level=ratios, levels=levels,
                   sigma_unit_mean_wm=CTX["sigma_unit"]), open(RES / "noise_calibration.json", "w"), indent=1)
    CTX["noise_scale"] = final
    print(out.round(5).T.to_string())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    p = 9
    s9 = synth(p, final)
    for a, (name, sel, f) in zip(ax[:2], [("white matter: noisy - clean", wm, lambda v: (v - clean)[wm]), ("background: noisy values (Rayleigh)", bg, lambda v: v[bg])]):
        bins = np.linspace(min(f(dl[p]).min(), f(s9).min()), max(f(dl[p]).max(), f(s9).max()), 90)
        a.hist(f(dl[p]), bins, density=True, alpha=.55, label="downloaded brainweb_msl_9")
        a.hist(f(s9), bins, density=True, alpha=.55, label=f"synthetic (scale {final:.3f})")
        a.set_yscale("log"); a.set_title(name + ", 9 %", fontsize=10); a.legend(fontsize=8)
    ax[2].plot(out.level, out.downloaded_wm_std, "o-", label="downloaded")
    ax[2].plot(out.level, out.synthetic_wm_std, "s--", label="synthetic")
    ax[2].set_xlabel("noise %"); ax[2].set_ylabel("std of noisy - clean in white matter"); ax[2].legend(); ax[2].grid(alpha=.3)
    plt.tight_layout(); fig.savefig(FIGS / "noise_validation.png", dpi=150)


# ============================================================ task 0: why is the "ceiling" not a ceiling?
def prf(tp, fp, fn):
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), dice_of(tp, fp, fn)


def stage_task0():
    old = OLD.RESULTS
    info = json.load(open(old / "slices.json")); slices = info["slices"]
    T0 = json.load(open(old / "threshold.json"))["T"]
    gt = np.load(old / "ground_truth.npz")
    rest = np.load(old / "restored.npz")
    lines, rows = [], []

    # (A) original experiment, original zone (WM + lesion labels) and original fixed threshold, 9 % noise
    def cnt(u, k):
        s, m = (u > T0) & gt["zone"][k], gt["mask"][k]
        return int((s & m).sum()), int((s & ~m).sum()), int((~s & m).sum())

    def add(name, us):
        c = np.array([cnt(us[k], k) for k in slices])
        per = [prf(*x) for x in c]
        pooled = prf(*c.sum(0))
        rows.append(dict(set="original 4 slices, downloaded 9 %", image=name,
                         precision_macro=np.mean([x[0] for x in per]), recall_macro=np.mean([x[1] for x in per]), dice_macro=np.mean([x[2] for x in per]),
                         precision_pooled=pooled[0], recall_pooled=pooled[1], dice_pooled=pooled[2], FP_pixels=int(c[:, 1].sum()), FN_pixels=int(c[:, 2].sum())))
    clean_img = {k: L.load_volume(0)[k] for k in slices}
    add("clean", clean_img)
    for var, label in (("raw", "noisy (raw magnitude)"), ("biascorr", "noisy, bias-corrected")):
        add(label, {k: rest[f"9|{var}|Noisy|{k}"] for k in slices})
    for m in ["Mean", "Gaussian", "Median", "Bilateral", "NLM", "Perona-Malik", "TV", "TGV"]:
        add(m + " (bias-corrected input)", {k: rest[f"9|biascorr|{m}|{k}"] for k in slices})

    # (B) the same on all 54 lesion slices and on the whole volume, clean image, original threshold
    clean = CTX["clean"]
    zone = CTX["rois"]["wm"]
    def vol_dice(zs, T, roi):
        tp = fp = fn = 0
        for z in zs:
            s, m = (clean[z] > T) & roi[z], CTX["mask"][z]
            tp += (s & m).sum(); fp += (s & ~m).sum(); fn += (~s & m).sum()
        return prf(tp, fp, fn)
    allz = np.arange(clean.shape[0])
    for name, zs in (("whole volume (all slices)", allz), ("54 lesion slices (>= 15 voxels)", CTX["slices"]), ("original 4 slices", slices)):
        p_, r_, d_ = vol_dice(zs, T0, zone)
        rows.append(dict(set="clean image, T = %.3f, WM+lesion zone" % T0, image=name, precision_pooled=p_, recall_pooled=r_, dice_pooled=d_))
    # (C) oracle thresholds on the clean image
    grid = np.arange(0.1, 1.2, 0.005)
    for rn in ROIS:
        for name, zs in (("whole volume", allz), ("54 lesion slices", CTX["slices"]), ("original 4 slices", slices)):
            d = [vol_dice(zs, T, CTX["rois"][rn])[2] for T in grid]
            rows.append(dict(set=f"clean image, oracle global threshold, ROI={rn}", image=name, dice_pooled=max(d), threshold=float(grid[int(np.argmax(d))])))
        ds = []
        for z in CTX["slices"]:
            roi, m, u = CTX["rois"][rn][z], CTX["mask"][z], clean[z]
            t = F.oracle_threshold(u, m, roi); tp, fp, fn, _ = F.seg_counts((u > t) & roi, m)
            ds.append(dice_of(tp, fp, fn))
        rows.append(dict(set=f"clean image, oracle threshold per slice, ROI={rn}", image="54 lesion slices (mean of slice Dice)", dice_macro=float(np.mean(ds))))

    # (D) does Rician noise inflate recall? downloaded volumes, 54 lesion slices, original threshold
    infl = []
    for level in (3, 7, 9):
        vol = L.load_volume(level)
        acc = {k: dict(tp=0, fp=0, fn=0) for k in ("clean", "raw", "biascorr")}
        les_sum = dict(clean=0., raw=0., biascorr=0.); n_les = 0
        wm_sum = dict(clean=0., raw=0., biascorr=0.); n_wm = 0
        up = down = nrim = nin = 0
        wm_above = dict(clean=0, raw=0, biascorr=0)
        for z in CTX["slices"]:
            raw = vol[z]; bc = F.biascorrect(raw, int(z)); cz = clean[z]
            m, roi, wmz = CTX["mask"][z], CTX["rois"]["wm"][z], CTX["lab"][z] == 3
            imgs = dict(clean=cz, raw=raw, biascorr=bc)
            for k, u in imgs.items():
                s = (u > T0) & roi
                acc[k]["tp"] += (s & m).sum(); acc[k]["fp"] += (s & ~m).sum(); acc[k]["fn"] += (~s & m).sum()
                les_sum[k] += u[m].sum(); wm_sum[k] += u[wmz].sum(); wm_above[k] += ((u > T0) & wmz).sum()
            n_les += m.sum(); n_wm += wmz.sum()
            rim = m & (cz <= T0); inn = m & (cz > T0)
            nrim += rim.sum(); nin += inn.sum()
            up += (rim & (raw > T0)).sum(); down += (inn & (raw <= T0)).sum()
        for k in ("clean", "raw", "biascorr"):
            p_, r_, d_ = prf(**acc[k])
            infl.append(dict(set=f"Rician inflation check, downloaded {level} %, 54 lesion slices, T={T0}", image=k, precision_pooled=p_, recall_pooled=r_, dice_pooled=d_,
                             mean_lesion_intensity=les_sum[k] / n_les, mean_wm_intensity=wm_sum[k] / n_wm, wm_voxels_above_T=int(wm_above[k]),
                             FP_pixels=int(acc[k]["fp"]), FN_pixels=int(acc[k]["fn"]),
                             lesion_rim_voxels_gained_by_noise=int(up) if k == "raw" else None,
                             lesion_core_voxels_lost_to_noise=int(down) if k == "raw" else None))
    # (E) the same quantities on the 27 evaluation slices of the new experiment (clean image; synthetic noise from the stored eval tables)
    zs = CTX["evals"]; nvox = F.lesion_voxels(zs); present = np.flatnonzero(nvox > 0); sbin = CTX["size_bin"]
    cov = np.zeros(CTX["nles"]); per = []
    for z in zs:
        r = F.full_eval(clean[z], int(z))
        tp, fp, fn = r["seg"][1, 0, :3]
        per.append((tp, fp, fn)); cov += r["cov"][1, 0]
    per = np.array(per)
    det = (cov[present] / nvox[present] >= 0.5)
    sm = sbin[present] == 0
    rows_e = [dict(set="clean image, 27 evaluation slices, fixed T, wm ROI", image="clean",
                   precision_macro=np.mean([prf(*x)[0] for x in per]), recall_macro=np.mean([prf(*x)[1] for x in per]),
                   dice_macro=np.mean([prf(*x)[2] for x in per]), precision_pooled=prf(*per.sum(0))[0], recall_pooled=prf(*per.sum(0))[1],
                   dice_pooled=prf(*per.sum(0))[2], detection50_all=float(det.mean()), detection50_small=float(det[sm].mean()))]
    ev = RES / "eval_slice.csv.gz"
    if ev.exists():
        e = pd.read_csv(ev)
        e = e[(e.roi == "wm") & (e.proto == "fixed") & (e.name.isin(["NoisyRaw|none", "Noisy|none"]))]
        e["precision"] = e.tp / np.maximum(e.tp + e.fp, 1); e["recall"] = e.tp / np.maximum(e.tp + e.fn, 1); e["dice"] = 2 * e.tp / np.maximum(2 * e.tp + e.fp + e.fn, 1)
        for (lv, nm), g in e.groupby(["level", "name"]):
            rows_e.append(dict(set=f"synthetic noise {lv}%, 27 evaluation slices, fixed T, wm ROI (mean over 10 seeds)", image=nm,
                               precision_macro=g.precision.mean(), recall_macro=g.recall.mean(), dice_macro=g.dice.mean(),
                               FP_pixels=g.fp.sum() / 10, FN_pixels=g.fn.sum() / 10))
    df = pd.DataFrame(rows + infl + rows_e)
    df.to_csv(RES / "task0_ceiling_diagnosis.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.round(3).to_string())




# ============================================================ tuning (Task 4)
def aggregate_tune(out, keys, zs, nseeds):
    """out: list of (level, seed, z, {key: light_eval}). Returns {key: metrics} pooled over tuning slices and seeds."""
    res = {}
    for k in keys:
        ps = np.array([o[3][k]["psnr"] for o in out])
        cnt = sum(o[3][k]["counts"] for o in out)
        su = sum(o[3][k]["su"] for o in out) / nseeds
        R = F.lesion_R(su, zs)
        res[k] = dict(PSNR=float(ps.mean()), Dice=float(dice_of(*cnt[0])), DiceFix=float(dice_of(*cnt[1])), R=float(np.nanmean(R)))
    return res


def select(table, base, frac):
    """table: {k: metrics}. Returns {objective: k}. Ties go to the weaker smoothing (smaller exponent sum)."""
    ks = list(table)
    best = {}
    best["psnr"] = max(ks, key=lambda k: (table[k]["PSNR"], -sum(k)))
    best["dice"] = max(ks, key=lambda k: (table[k]["Dice"], -sum(k)))
    best["dicefix"] = max(ks, key=lambda k: (table[k]["DiceFix"], -sum(k)))
    gain = table[best["psnr"]]["PSNR"] - base["PSNR"]
    if gain <= 0:                                   # method cannot beat the noisy image in PSNR: constraint infeasible,
        best["contrast"] = best["psnr"]             # fall back to the best-PSNR setting (flagged in tuned_params.json)
    else:
        feas = [k for k in ks if table[k]["PSNR"] >= base["PSNR"] + frac * gain]
        best["contrast"] = max(feas, key=lambda k: (table[k]["R"], sum(k)))
    return best


def hard_k(method, a):
    """Smallest / largest exponent allowed by the hard value limits of axis a."""
    spec = CFG["grids"][method]
    start, fac = spec["axes"][a]
    lo, hi = spec["hard"][a]
    return int(np.ceil(np.log(lo / start) / np.log(fac) - 1e-9)), int(np.floor(np.log(hi / start) / np.log(fac) + 1e-9))


def edge_flags(method, ranges, k):
    """(axis, side, at_hard_bound) for every axis on which k sits on the current grid edge."""
    flags = []
    for a, kk in zip(CFG["grids"][method]["axes"], k):
        hl, hh = hard_k(method, a)
        if kk == ranges[a][0]:
            flags.append((a, "low", kk <= hl))
        if kk == ranges[a][1]:
            flags.append((a, "high", kk >= hh))
    return flags


def tune_one(method, level, grid_rows):
    spec = CFG["grids"][method]
    axes = list(spec["axes"])
    ranges = {a: list(spec["init"][a]) for a in axes}
    zs, seeds = CTX["tune"], CFG["seeds_tune"]
    done, base, log = {}, None, []
    for rnd in range(CFG["max_widen"] + 1):
        pts = [(k, p) for k, p in F.grid_points(method, ranges) if k not in done]
        if pts:
            tasks = [(level, s, int(z), method, pts) for s in seeds for z in zs]
            out = run_pool(F.tune_task, tasks)
            agg = aggregate_tune(out, [k for k, _ in pts] + ["__noisy__"], zs, len(seeds))
            base = agg.pop("__noisy__")
            for k, p in pts:
                done[k] = dict(agg[k], params=p)
        chosen = select(done, base, CFG["contrast_frac"])
        widen = {}
        for obj, k in chosen.items():
            for a, side, hard in edge_flags(method, ranges, k):
                if not hard:
                    widen.setdefault(a, set()).add(side)
        log.append(dict(round=rnd, ranges={a: list(v) for a, v in ranges.items()}, widened=[f"{a}:{','.join(sorted(s))}" for a, s in widen.items()]))
        print(f"   {method} {level}%: round {rnd}, ranges {ranges}, widen {widen}", flush=True)
        if not widen or rnd == CFG["max_widen"]:
            break
        for a, sides in widen.items():
            hl, hh = hard_k(method, a)
            if "low" in sides:
                ranges[a][0] = max(ranges[a][0] - CFG["widen_step"], hl)
            if "high" in sides:
                ranges[a][1] = min(ranges[a][1] + CFG["widen_step"], hh)
    final = {}
    for obj, k in chosen.items():
        final[obj] = dict(params=done[k]["params"], k=list(k), PSNR=done[k]["PSNR"], Dice_otsu=done[k]["Dice"],
                          Dice_fixed=done[k]["DiceFix"], R=done[k]["R"],
                          no_psnr_gain_over_noisy=bool(done[chosen["psnr"]]["PSNR"] <= base["PSNR"]),
                          at_edge=[f"{a}:{side}" + (" (hard bound)" if hard else "") for a, side, hard in edge_flags(method, ranges, k)])
    for k, v in done.items():
        grid_rows.append(dict(level=level, method=method, k=json.dumps(list(k)), params=json.dumps(v["params"]), PSNR=v["PSNR"],
                              Dice_otsu_wm=v["Dice"], Dice_fixed_wm=v["DiceFix"], R=v["R"], noisy_PSNR=base["PSNR"],
                              noisy_Dice_otsu_wm=base["Dice"], noisy_Dice_fixed_wm=base["DiceFix"], noisy_R=base["R"]))
    return final, log, base


def stage_tune():
    tuned, widen_log, grid_rows, bases = {}, {}, [], {}
    for level in CFG["levels"]:
        tuned[level] = {}
        for method in CFG["tuned_methods"]:
            t0 = time.time()
            final, log, base = tune_one(method, level, grid_rows)
            tuned[level][method] = final
            widen_log[f"{level}|{method}"] = log
            bases[level] = base
            print(f"== tuned {method} at {level}%: " + ", ".join(f"{o}: {v['params']}" for o, v in final.items()) + f"  ({time.time() - t0:.0f} s)", flush=True)
            json.dump(dict(tuned=tuned, widen_log=widen_log, noisy_tuning_baseline={str(k): v for k, v in bases.items()}),
                      open(RES / "tuned_params.json", "w"), indent=1)
            pd.DataFrame(grid_rows).to_csv(RES / "tuning_grid.csv", index=False)
    print("tuning done")


# ============================================================ evaluation (Tasks 2, 3)
def build_cfgs(level, tuned):
    cfgs = [("NoisyRaw|none", "NoisyRaw", {}), ("Noisy|none", "Noisy", {})]
    for m in CFG["tuned_methods"]:
        for obj in CFG["objectives"]:
            cfgs.append((f"{m}|{obj}", m, tuned[str(level)][m][obj]["params"]))
    return cfgs


def stage_eval():
    tuned = json.load(open(RES / "tuned_params.json"))["tuned"]
    srows, COV, SU = [], {}, {}
    zs = CTX["evals"]
    for level in CFG["levels"]:
        cfgs = build_cfgs(level, tuned)
        tasks = [(level, seed, int(z), cfgs) for seed in CFG["seeds_eval"] for z in zs]
        print(f" level {level}%: {len(tasks)} tasks x {len(cfgs)} configs", flush=True)
        for lv, seed, z, res in run_pool(F.eval_task, tasks):
            for name, r in res.items():
                for ri, rn in enumerate(ROIS):
                    for pi, pn in enumerate(PROTOS):
                        tp, fp, fn, fpc, thr = r["seg"][ri, pi]
                        srows.append((lv, seed, z, name, rn, pn, r["psnr"], r["ssim"], tp, fp, fn, fpc, thr))
                key = (lv, seed, name)
                COV[key] = COV.get(key, 0) + r["cov"]
                SU[key] = SU.get(key, 0) + r["su"]
    sl = pd.DataFrame(srows, columns=["level", "seed", "slice", "name", "roi", "proto", "PSNR", "SSIM", "tp", "fp", "fn", "fp_comp", "thr"])
    sl[["method", "objective"]] = sl.name.str.split("|", expand=True)
    sl.to_csv(RES / "eval_slice.csv.gz", index=False)
    nvox = F.lesion_voxels(zs)
    present = np.flatnonzero(nvox > 0)
    lrows, rrows = [], []
    for (lv, seed, name), cov in COV.items():
        R = F.lesion_R(SU[(lv, seed, name)], zs)
        for i in present:
            rrows.append((lv, seed, name, i + 1, R[i]))
            for ri, rn in enumerate(ROIS):
                for pi, pn in enumerate(PROTOS):
                    lrows.append((lv, seed, name, rn, pn, i + 1, int(cov[ri, pi, i])))
    le = pd.DataFrame(lrows, columns=["level", "seed", "name", "roi", "proto", "lesion", "cov_vox"])
    le["nvox"] = nvox[le.lesion - 1].astype(int)
    le["size"] = CTX["sizes"][le.lesion - 1]
    le["size_bin"] = CTX["size_bin"][le.lesion - 1]
    le.to_csv(RES / "eval_lesion.csv.gz", index=False)
    pd.DataFrame(rrows, columns=["level", "seed", "name", "lesion", "R"]).to_csv(RES / "eval_R.csv.gz", index=False)
    print("eval done:", len(sl), len(le))


# ============================================================ statistics (Task 5)
BIN_NAMES = ["small", "medium", "large"]


def load_eval():
    sl = pd.read_csv(RES / "eval_slice.csv.gz")
    le = pd.read_csv(RES / "eval_lesion.csv.gz")
    rr = pd.read_csv(RES / "eval_R.csv.gz")
    sl["precision"] = np.where(sl.tp + sl.fp > 0, sl.tp / np.maximum(sl.tp + sl.fp, 1), 0.0)
    sl["recall"] = sl.tp / np.maximum(sl.tp + sl.fn, 1)
    sl["dice"] = 2 * sl.tp / np.maximum(2 * sl.tp + sl.fp + sl.fn, 1)
    for f in CFG["detect_fracs"]:
        le[f"det{int(f * 100)}"] = (le.cov_vox / le.nvox >= f).astype(float)
    return sl, le, rr


def stage_stats():
    sl, le, rr = load_eval()
    keys = ["level", "name", "roi", "proto", "seed"]
    m = sl.groupby(keys).agg(PSNR=("PSNR", "mean"), SSIM=("SSIM", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
                             dice=("dice", "mean"), fp_comp=("fp_comp", "mean"), thr=("thr", "mean")).reset_index()
    dets = [f"det{int(f * 100)}" for f in CFG["detect_fracs"]]
    d_all = le.groupby(keys).agg(**{d: (d, "mean") for d in dets}).reset_index()
    parts = [d_all]
    for b, bn in enumerate(BIN_NAMES):
        x = le[le.size_bin == b].groupby(keys).agg(**{f"{d}_{bn}": (d, "mean") for d in dets}).reset_index()
        parts.append(x)
    for p in parts:
        m = m.merge(p, on=keys, how="left")
    r = rr.groupby(["level", "name", "seed"]).R.mean().rename("R").reset_index()
    for b, bn in enumerate(BIN_NAMES):
        sz = rr.merge(le[["lesion", "size_bin"]].drop_duplicates(), on="lesion")
        x = sz[sz.size_bin == b].groupby(["level", "name", "seed"]).R.mean().rename(f"R_{bn}").reset_index()
        r = r.merge(x, on=["level", "name", "seed"], how="left")
    m = m.merge(r, on=["level", "name", "seed"], how="left")
    m.to_csv(RES / "metrics_by_seed.csv", index=False)
    val = [c for c in m.columns if c not in keys]
    g = m.groupby(["level", "name", "roi", "proto"])[val]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reset_index()
    summ[["method", "objective"]] = summ.name.str.split("|", expand=True)
    summ.to_csv(RES / "summary_metrics.csv", index=False)

    # ---- paired comparisons with bootstrap CIs
    rng = np.random.default_rng(CFG["boot_seed"])
    B = CFG["boot"]

    def ci(v, weights=None):
        v = np.asarray(v, float); v = v[~np.isnan(v)]
        if len(v) < 3:
            return np.nan, np.nan, np.nan
        idx = rng.integers(0, len(v), (B, len(v)))
        bm = v[idx].mean(1)
        return float(v.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))

    dpiv = {k: g_.pivot(index="seed", columns="slice", values="dice") for k, g_ in sl.groupby(["level", "name", "roi", "proto"])}
    rpiv = {k: g_.pivot(index="seed", columns="lesion", values="R") for k, g_ in rr.groupby(["level", "name"])}
    lpiv = {}
    for k, g_ in le.groupby(["level", "name", "roi", "proto"]):
        for d in dets:
            lpiv[k + (d,)] = g_.pivot(index="seed", columns="lesion", values=d)
    small_ids = set(np.flatnonzero(CTX["size_bin"] == 0) + 1)
    rows = []
    pairs = [("TV", "Noisy"), ("TGV", "Noisy"), ("NLM", "Noisy"), ("TGV", "TV"), ("TV", "NLM"), ("TGV", "NLM")]
    for level in CFG["levels"]:
        for obj in CFG["objectives"]:
            def nm(x):
                return "Noisy|none" if x == "Noisy" else f"{x}|{obj}"
            for A, Bm in pairs:
                a_, b_ = nm(A), nm(Bm)
                for pn in PROTOS:                                   # Dice, wm ROI: cluster bootstrap over slices, and over (slice, seed) units
                    da, db = dpiv[(level, a_, "wm", pn)], dpiv[(level, b_, "wm", pn)]
                    diff = (da - db)
                    mean_, lo, hi = ci(diff.mean(0).values)
                    _, lo2, hi2 = ci(diff.values.ravel())
                    rows.append(dict(level=level, objective=obj, A=A, B=Bm, metric=f"Dice ({pn}, wm)", unit="slices (seed-averaged)",
                                     n=diff.shape[1], diff=mean_, lo=lo, hi=hi, naive_lo=lo2, naive_hi=hi2))
                ra, rb = rpiv[(level, a_)], rpiv[(level, b_)]       # contrast retention: bootstrap over lesions
                dr = (ra.mean(0) - rb.mean(0)).values
                mean_, lo, hi = ci(dr)
                rows.append(dict(level=level, objective=obj, A=A, B=Bm, metric="contrast R", unit="lesions", n=int(np.sum(~np.isnan(dr))), diff=mean_, lo=lo, hi=hi))
                for pn in ("fixed", "oracle"):                      # detection
                    for d in dets:
                        la, lb = lpiv[(level, a_, "wm", pn, d)], lpiv[(level, b_, "wm", pn, d)]
                        dd = (la.mean(0) - lb.mean(0))
                        for lab_, sel in (("all", dd.index), ("small", [i for i in dd.index if i in small_ids])):
                            mean_, lo, hi = ci(dd.loc[sel].values)
                            rows.append(dict(level=level, objective=obj, A=A, B=Bm, metric=f"detection {d[3:]}% ({pn}, wm, {lab_})", unit="lesions",
                                             n=len(sel), diff=mean_, lo=lo, hi=hi))
    cmp_ = pd.DataFrame(rows)
    cmp_["significant"] = (cmp_.lo > 0) | (cmp_.hi < 0)
    cmp_.to_csv(RES / "paired_comparisons.csv", index=False)
    print(f"{len(cmp_)} paired comparisons, {int(cmp_.significant.sum())} with a 95% CI excluding 0")

# ============================================================ figures and tables (Task 6)
COL = {"Noisy": "0.45", "Gaussian": "tab:green", "Bilateral": "tab:purple", "Perona-Malik": "tab:pink", "NLM": "tab:brown",
       "TV": "k", "TGV": "tab:olive"}
LW = {"TV": 2.6, "TGV": 2.6}
PLOT_METHODS = ["Noisy", "Gaussian", "Bilateral", "Perona-Malik", "NLM", "TV", "TGV"]


def mname(m, obj):
    return "Noisy|none" if m == "Noisy" else f"{m}|{obj}"


def fig1(summ, obj, roi="wm", tag=""):
    import matplotlib.pyplot as plt
    rows = [("dice", "Dice"), ("precision", "precision"), ("recall", "recall"), ("fp_comp", "false-positive components / slice")]
    fig, ax = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
    for j, pn in enumerate(PROTOS):
        for i, (k, lab) in enumerate(rows):
            for m in PLOT_METHODS:
                d = summ[(summ.name == mname(m, obj)) & (summ.roi == roi) & (summ.proto == pn)].sort_values("level")
                ax[i, j].errorbar(d.level, d[f"{k}_mean"], d[f"{k}_std"], marker="o", ms=4, capsize=2, color=COL[m], lw=LW.get(m, 1.1),
                                  ls="--" if m == "Noisy" else "-", label=m)
            ax[i, j].grid(alpha=.3)
            if j == 0:
                ax[i, j].set_ylabel(lab)
            if i == 0:
                ax[i, j].set_title({"fixed": "(a) fixed threshold from clean image", "otsu": "(b) per-image Otsu", "oracle": "(c) per-image oracle (upper bound)"}[pn], fontsize=10)
        ax[-1, j].set_xlabel("noise (%)"); ax[-1, j].set_xticks(CFG["levels"])
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"lesion segmentation vs noise, ROI = {'white matter + lesion' if roi == 'wm' else 'brain mask (labels 1,2,3,8,10)'}, "
                 f"parameters tuned for: {OBJ_NAME[obj]}; mean +/- std over {len(CFG['seeds_eval'])} seeds", fontsize=10)
    plt.tight_layout(); fig.savefig(FIGS / f"fig1_segmentation_vs_noise_{obj}{tag}.png", dpi=130); plt.close(fig)


def fig1b(summ):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    for a, obj in zip(ax, CFG["objectives"]):
        for m in PLOT_METHODS:
            d = summ[(summ.name == mname(m, obj)) & (summ.roi == "wm") & (summ.proto == "fixed")].sort_values("level")
            a.errorbar(d.level, d.R_mean, d.R_std, marker="o", ms=4, capsize=2, color=COL[m], lw=LW.get(m, 1.1), ls="--" if m == "Noisy" else "-", label=m)
        a.set_title(f"tuned for {OBJ_NAME[obj]}", fontsize=9); a.set_xlabel("noise (%)"); a.set_xticks(CFG["levels"]); a.grid(alpha=.3)
    ax[0].set_ylabel("contrast retention R"); ax[0].legend(fontsize=7)
    plt.tight_layout(); fig.savefig(FIGS / "fig1b_contrast_retention_vs_noise.png", dpi=130); plt.close(fig)


def fig2(summ, obj):
    import matplotlib.pyplot as plt
    levels = [9, 20]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
    nb = [int(((F.lesion_voxels(CTX["evals"]) > 0) & (CTX["size_bin"] == b)).sum()) for b in range(3)]
    for i, lv in enumerate(levels):
        for j, pn in enumerate(PROTOS):
            for q, m in enumerate(PLOT_METHODS):
                d = summ[(summ.name == mname(m, obj)) & (summ.roi == "wm") & (summ.proto == pn) & (summ.level == lv)].iloc[0]
                x = np.arange(3) + (q - 3) * 0.12
                ax[i, j].bar(x, [d[f"det50_{b}_mean"] for b in BIN_NAMES], 0.12, yerr=[d[f"det50_{b}_std"] for b in BIN_NAMES], color=COL[m], label=m, capsize=1.5)
            ax[i, j].set_xticks(range(3)); ax[i, j].set_xticklabels([f"{bn}\n(n={n})" for bn, n in zip(["small <20 vox", "medium 20-100", "large >100"], nb)], fontsize=8)
            ax[i, j].set_title(f"{lv}% noise, {pn}", fontsize=9); ax[i, j].grid(alpha=.3, axis="y")
        ax[i, 0].set_ylabel("lesion detection rate (>= 50% covered)")
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"detection vs lesion size, wm ROI, parameters tuned for: {OBJ_NAME[obj]}; mean +/- std over seeds", fontsize=10)
    plt.tight_layout(); fig.savefig(FIGS / f"fig2_detection_by_size_{obj}.png", dpi=130); plt.close(fig)


def fig3():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    g = pd.read_csv(RES / "tuning_grid.csv")
    g["p"] = g.params.apply(json.loads)
    g["c"] = g.p.apply(lambda p: p.get("c")); g["r"] = g.p.apply(lambda p: p.get("r"))
    ratios = [0.125, 0.5, 2.0, 8.0]
    cmap = {0.125: "tab:blue", 0.5: "tab:green", 2.0: "tab:orange", 8.0: "tab:red"}
    fig, ax = plt.subplots(2, 4, figsize=(18, 7.5))
    for i, lv in enumerate((9, 20)):
        tv = g[(g.method == "TV") & (g.level == lv)].sort_values("c")
        tg = g[(g.method == "TGV") & (g.level == lv)]
        for j, (col, lab) in enumerate([("Dice_fixed_wm", "Dice (fixed T)"), ("Dice_otsu_wm", "Dice (Otsu)"), ("R", "contrast retention R"), ("PSNR", "PSNR (dB)")]):
            a = ax[i, j]
            a.plot(tv.c, tv[col], "k-o", ms=3, lw=2.6, label="TV (lambda / sigma)")
            for r in ratios:
                d = tg[np.isclose(tg.r, r)].sort_values("c")
                a.plot(d.c, d[col], "-o", ms=3, color=cmap[r], label=f"TGV alpha0/alpha1 = {r:g} (x = alpha1 / sigma)")
            a.axhline(g[(g.level == lv)][f"noisy_{col}" if col != "R" and col != "PSNR" else ("noisy_R" if col == "R" else "noisy_PSNR")].iloc[0], color="0.5", ls="--", label="noisy")
            a.set_xscale("log"); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks([0.125, 0.5, 2, 8, 32]); a.set_xticklabels(["0.125", "0.5", "2", "8", "32"])
            a.set_xlabel("regularization strength / sigma"); a.set_ylabel(lab); a.grid(alpha=.3); a.set_title(f"{lv}% noise, tuning slices", fontsize=9)
    ax[0, 0].legend(fontsize=6.5)
    plt.tight_layout(); fig.savefig(FIGS / "fig3_dice_contrast_vs_regularization.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for k, (lv, col, lab) in enumerate([(9, "R", "contrast retention R"), (20, "R", "contrast retention R"), (9, "Dice_fixed_wm", "Dice (fixed T)"), (20, "Dice_fixed_wm", "Dice (fixed T)")]):
        a = ax[k]
        tv = g[(g.method == "TV") & (g.level == lv)]
        a.scatter(tv.PSNR, tv[col], c="k", s=22, label="TV")
        for r in ratios:
            d = g[(g.method == "TGV") & (g.level == lv) & np.isclose(g.r, r)]
            a.scatter(d.PSNR, d[col], s=22, color=cmap[r], label=f"TGV ratio {r:g}")
        a.axhline(g[g.level == lv]["noisy_" + ("R" if col == "R" else "Dice_fixed_wm")].iloc[0], color="0.5", ls="--")
        a.axvline(g[g.level == lv].noisy_PSNR.iloc[0], color="0.5", ls=":")
        a.set_xlabel("PSNR (dB)"); a.set_ylabel(lab); a.set_title(f"{lv}% noise: trade-off with PSNR (dashed = noisy)", fontsize=9); a.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); fig.savefig(FIGS / "fig3b_tradeoff_with_psnr.png", dpi=130); plt.close(fig)


def fig4(tuned, obj="dicefix"):
    import matplotlib.pyplot as plt
    ev = CTX["evals"]; sb = CTX["size_bin"]
    best = None
    for i in np.flatnonzero(sb == 0):
        for z in ev:
            n = int((CTX["lab3"][z] == i + 1).sum())
            if n >= 6 and (best is None or n > best[0]):
                best = (n, int(z), i + 1)
    n, z, lid = best
    ys, xs = np.where(CTX["lab3"][z] == lid)
    cy, cx = int(ys.mean()), int(xs.mean())
    sl = (slice(max(cy - 18, 0), cy + 18), slice(max(cx - 18, 0), cx + 18))
    fig, ax = plt.subplots(2, 5, figsize=(15, 7.6))
    for i, lv in enumerate((9, 20)):
        sig = F.sigma_nom(lv)
        raw = F.noisy_slice(z, lv, 0); ub = F.biascorrect(raw, z)
        imgs = [("clean", CTX["clean"][z]), ("noisy", ub)]
        for m in ("NLM", "TV", "TGV"):
            imgs.append((f"{m} ({OBJ_NAME[obj]}-tuned)", F.apply(m, ub, tuned[str(lv)][m][obj]["params"], sig)))
        for a, (name, u) in zip(ax[i], imgs):
            seg = (u > CTX["T_fixed"]["wm"]) & CTX["rois"]["wm"][z]
            cov = (seg & (CTX["lab3"][z] == lid)).sum() / n
            a.imshow(u[sl], cmap="gray", vmin=0, vmax=0.9, interpolation="nearest")
            a.contour(CTX["mask"][z][sl], [0.5], colors="r", linewidths=0.8)
            a.contour(seg[sl], [0.5], colors="c", linewidths=0.8, linestyles="--")
            a.set_title(f"{name}\nlesion {lid}: {int(round(cov * n))}/{n} px covered" if lv else name, fontsize=8); a.axis("off")
        ax[i, 0].text(-0.05, 0.5, f"{lv}% noise", transform=ax[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
    fig.suptitle(f"small lesion ({int(CTX['sizes'][lid - 1])} voxels in 3D, {n} px in slice {z}); red = ground truth, cyan dashed = fixed-threshold segmentation; seed 0", fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.0); fig.savefig(FIGS / "fig4_small_lesion_zoom.png", dpi=140); plt.close(fig)


def table_md(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r, c) for c in cols) + " |")
    return "\n".join(lines)


def summary_table(summ):
    rows = []
    for lv in (9, 20):
        for m, obj in [("Noisy", None), ("Gaussian", "psnr"), ("Bilateral", "psnr"), ("Perona-Malik", "psnr"), ("NLM", "psnr"), ("NLM", "dicefix"),
                       ("TV", "psnr"), ("TV", "dicefix"), ("TV", "contrast"), ("TGV", "psnr"), ("TGV", "dicefix"), ("TGV", "contrast")]:
            name = "Noisy|none" if m == "Noisy" else f"{m}|{obj}"
            d = summ[(summ.name == name) & (summ.roi == "wm") & (summ.proto == "fixed") & (summ.level == lv)].iloc[0]
            rows.append(dict(noise=f"{lv}%", method=m, tuned_for=("-" if obj is None else OBJ_NAME[obj].split(" (")[0].split(",")[0] if obj != "dicefix" else "Dice (fixed T)"),
                             **{k: (d[f"{k}_mean"], d[f"{k}_std"]) for k in ("PSNR", "SSIM", "dice", "R", "det50_small")}))
    df = pd.DataFrame(rows)
    flat = df.copy()
    for k in ("PSNR", "SSIM", "dice", "R", "det50_small"):
        flat[k + "_mean"] = df[k].apply(lambda t: t[0]); flat[k + "_std"] = df[k].apply(lambda t: t[1]); flat = flat.drop(columns=k)
    flat.to_csv(RES / "summary_table_slide.csv", index=False)
    f = lambda r, c: (f"{r[c][0]:.2f} +/- {r[c][1]:.2f}" if c == "PSNR" else f"{r[c][0]:.3f} +/- {r[c][1]:.3f}") if isinstance(r[c], tuple) else str(r[c])
    names = {"PSNR": "PSNR (dB)", "SSIM": "SSIM", "dice": "Dice (fixed T)", "R": "contrast R", "det50_small": "small-lesion detection"}
    out = []
    for lv in ("9%", "20%"):
        d = df[df.noise == lv].rename(columns=names)
        out.append(f"**{lv} noise** (mean +/- std over {len(CFG['seeds_eval'])} noise seeds; evaluation slices only; Dice and detection with the fixed clean-image threshold in white matter + lesion)\n")
        out.append(table_md(d, ["method", "tuned_for"] + list(names.values()), f) + "\n")
    open(RES / "summary_table_slide.md", "w").write("\n".join(out))
    print("\n".join(out))


def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 100, "image.interpolation": "nearest"})
    summ = pd.read_csv(RES / "summary_metrics.csv")
    tuned = json.load(open(RES / "tuned_params.json"))["tuned"]
    for obj in CFG["objectives"]:
        fig1(summ, obj)
        fig2(summ, obj)
    fig1(summ, "dicefix", roi="brain", tag="_brain_roi")
    fig1b(summ)
    fig3()
    fig4(tuned)
    summary_table(summ)


# ============================================================ sanity checks (Task 7)
def stage_sanity():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.restoration import denoise_tv_chambolle
    from src.tv import tv_chambolle
    out = []
    clean = CTX["clean"]
    # 1. clean image with oracle threshold = the real segmentation ceiling
    for rn in ROIS:
        for name, zs in (("tuning slices", CTX["tune"]), ("evaluation slices", CTX["evals"])):
            ds, ts = [], []
            for z in zs:
                m, roi, u = CTX["mask"][z], CTX["rois"][rn][z], clean[z]
                t = F.oracle_threshold(u, m, roi); tp, fp, fn, _ = F.seg_counts((u > t) & roi, m)
                ds.append(dice_of(tp, fp, fn)); ts.append(t)
            tp = fp = fn = 0
            for z in zs:
                s_, m = (clean[z] > CTX["T_fixed"][rn]) & CTX["rois"][rn][z], CTX["mask"][z]
                tp += (s_ & m).sum(); fp += (s_ & ~m).sum(); fn += (~s_ & m).sum()
            out.append(f"clean image, ROI={rn}, {name}: Dice with per-slice oracle threshold = {np.mean(ds):.3f} (mean of slice Dice, mean threshold {np.mean(ts):.3f}); "
                       f"with the fixed threshold {CTX['T_fixed'][rn]:.3f}: pooled Dice {dice_of(tp, fp, fn):.3f}")
    # 2. TV against scikit-image
    z = int(CTX["evals"][10]); f_ = F.biascorrect(F.noisy_slice(z, 9, 0), z)
    for lam in (0.03, 0.06, 0.1):
        a = tv_chambolle(f_, lam, n_iter=10000, tol=0); b = denoise_tv_chambolle(f_, weight=lam, eps=1e-12, max_num_iter=20000)
        d = float(np.abs(a - b).max()); assert d < 2e-3
        out.append(f"TV vs skimage denoise_tv_chambolle, lambda={lam}: max |diff| = {d:.2e}  OK")
    # 3. fixed seeds reproduce identical results (noise, denoising, all metrics) and match the stored evaluation
    tuned = json.load(open(RES / "tuned_params.json"))["tuned"]
    cfgs = build_cfgs(9, tuned)
    r1, r2 = F.eval_task((9, 3, z, cfgs)), F.eval_task((9, 3, z, cfgs))
    same = all(np.array_equal(r1[3][n]["seg"], r2[3][n]["seg"]) and r1[3][n]["psnr"] == r2[3][n]["psnr"] and np.array_equal(r1[3][n]["cov"], r2[3][n]["cov"]) for n in r1[3])
    assert same
    sl = pd.read_csv(RES / "eval_slice.csv.gz")
    row = sl[(sl.level == 9) & (sl.seed == 3) & (sl.slice == z) & (sl.name == "TGV|psnr") & (sl.roi == "wm") & (sl.proto == "fixed")].iloc[0]
    assert abs(row.PSNR - r1[3]["TGV|psnr"]["psnr"]) < 1e-9 and row.tp == r1[3]["TGV|psnr"]["seg"][1, 0, 0]
    out.append("two runs of the same (level, seed, slice) task give identical arrays, and they equal the stored evaluation rows  OK")
    # 4. tuning and evaluation are disjoint (slices and noise seeds); tuning code only iterates over CTX['tune']
    assert set(CTX["tune"]).isdisjoint(set(CTX["evals"])) and set(CFG["seeds_tune"]).isdisjoint(set(CFG["seeds_eval"]))
    assert set(sl.slice.unique()) == set(int(x) for x in CTX["evals"])
    out.append(f"tuning slices ({len(CTX['tune'])}) and evaluation slices ({len(CTX['evals'])}) are disjoint; tuning seeds {CFG['seeds_tune']} and evaluation seeds "
               f"{CFG['seeds_eval'][0]}-{CFG['seeds_eval'][-1]} are disjoint; eval_slice.csv contains only evaluation slices  OK")
    open(RES / "sanity_checks.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    # 5. visual spot check of three lesion overlays (large, medium, small lesion slices; noisy 9% image with the fixed segmentation)
    cnt = {int(z): int(CTX["mask"][z].sum()) for z in CTX["evals"]}
    order = sorted(cnt, key=cnt.get)
    picks = [order[-1], order[len(order) // 2], order[0]]
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.5))
    for j, z in enumerate(picks):
        ub = F.biascorrect(F.noisy_slice(z, 9, 0), z)
        ys, xs = np.where(CTX["mask"][z]); cy, cx = int(ys.mean()), int(xs.mean())
        sl_ = (slice(max(cy - 35, 0), cy + 35), slice(max(cx - 35, 0), cx + 35))
        seg = (ub > CTX["T_fixed"]["wm"]) & CTX["rois"]["wm"][z]
        for i, (u, nm) in enumerate(((clean[z], "clean"), (ub, "noisy 9 % (bias-corrected)"))):
            ax[i, j].imshow(u[sl_], cmap="gray", vmin=0, vmax=0.9)
            ax[i, j].contour(CTX["mask"][z][sl_], [0.5], colors="r", linewidths=0.8)
            if i == 1:
                ax[i, j].contour(seg[sl_], [0.5], colors="c", linewidths=0.7, linestyles="--")
            ax[i, j].set_title(f"slice {z} ({cnt[z]} lesion px), {nm}", fontsize=9); ax[i, j].axis("off")
    fig.suptitle("spot check: red = ground-truth lesion mask, cyan dashed = fixed-threshold segmentation", fontsize=10)
    plt.tight_layout(); fig.savefig(FIGS / "sanity_overlays.png", dpi=110); plt.close(fig)

# ============================================================ report tables
def stage_report():
    j = json.load(open(RES / "tuned_params.json"))
    lines = ["| noise | method | objective | parameters | tuning PSNR | tuning Dice (fixed T) | tuning R | grid edge |", "|---|---|---|---|---|---|---|---|"]
    for lv in CFG["levels"]:
        for m in ("TV", "TGV", "NLM", "Bilateral", "Perona-Malik", "Gaussian"):
            for o in CFG["objectives"]:
                v = j["tuned"][str(lv)][m][o]
                p = ", ".join(f"{k}={x:.3g}" for k, x in v["params"].items())
                lines.append(f"| {lv}% | {m} | {o} | {p} | {v['PSNR']:.2f} | {v['Dice_fixed']:.3f} | {v['R']:.3f} | {'; '.join(v['at_edge']) or 'interior'}"
                             f"{' (no PSNR gain over noisy)' if v['no_psnr_gain_over_noisy'] and o == 'contrast' else ''} |")
    open(RES / "tuned_params_table.md", "w").write("\n".join(lines) + "\n")
    cmp_ = pd.read_csv(RES / "paired_comparisons.csv")
    pairs = [("TV", "Noisy"), ("TGV", "Noisy"), ("NLM", "Noisy"), ("TGV", "TV"), ("TV", "NLM"), ("TGV", "NLM")]
    out = []
    for obj in ("psnr", "dicefix", "contrast"):
        for met in ("Dice (fixed, wm)", "contrast R", "detection 50% (fixed, wm, small)", "detection 50% (fixed, wm, all)"):
            out.append(f"\n**parameters tuned for `{obj}` - {met}** (difference A - B, 95% bootstrap CI; * = CI excludes 0)\n")
            out.append("| noise | " + " | ".join(f"{a} - {b}" for a, b in pairs) + " |")
            out.append("|---|" + "---|" * len(pairs))
            for lv in CFG["levels"]:
                cells = []
                for a, b in pairs:
                    r = cmp_[(cmp_.level == lv) & (cmp_.objective == obj) & (cmp_.A == a) & (cmp_.B == b) & (cmp_.metric == met)].iloc[0]
                    cells.append(f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]{'*' if r['significant'] else ''}")
                out.append(f"| {lv}% | " + " | ".join(cells) + " |")
    open(RES / "key_comparisons.md", "w").write("\n".join(out) + "\n")
    print("report tables written")


def main():
    F.configure(CFG)
    stages = sys.argv[1:] or ["prep", "noise", "task0", "tune", "eval", "stats", "figures", "sanity"]
    for st in stages:
        print(f"== stage {st}", flush=True)
        globals()[f"stage_{st}"]()


if __name__ == "__main__":
    main()
