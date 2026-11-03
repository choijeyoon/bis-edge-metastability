"""Evoked-response and nuisance controls of the BIS study applied to AOMIC PIOP1 and PIOP2 emotion matching
(angry and fearful faces minus ovals). Same operations as control_analyses.py: 4 dummy volumes dropped, regressions fitted
within run on the post-dummy volumes, GSR in the same model, z-scoring within the concatenated windows of a condition.

Fixed before this script was first run:
  Comparison of interest: the regressed reduction, synchrony-based EM after GSR and nuisance regression, Schaefer 400,
  block-length windows (15 TR, the counterpart of 9 TR in the BIS blocks), at shifts of 0 and 2 TR, in PIOP1, PIOP2 and both.
  Two-tailed 10,000-draw sign-flip permutation on d, seed 20260911. All other rows are descriptive: other variants,
  edge-wise EM, the no-GSR contrasts, 9-TR windows, run normalization and the amplitude checks.
  Validity check: the same functions applied to the BIS runs must reproduce control_analyses_subject.csv.

usage: python aomic_controls.py <BIS_edge root> <out_dir>
"""
import glob, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
TR, DUMMY, SEED = 2.0, 4, 20260911
MOTION = [f"{a}_{x}" for a in ("trans", "rot") for x in "xyz"]
VARIANTS = ("base", "evoked", "nuisance", "both", "trend", "motion24", "wmcsf")


def zscore(ts):
    mu = ts.mean(1, keepdims=True); sd = ts.std(1, keepdims=True, ddof=1); sd[sd == 0] = 1; return (ts - mu) / sd


def regress(ts, X):
    X = np.column_stack([np.ones(X.shape[0]), X]); beta, *_ = np.linalg.lstsq(X, ts.T, rcond=None); return ts - (X @ beta).T


def regress_gs(ts, gs):
    gs = gs - gs.mean(); beta = (ts * gs).sum(1) / (gs @ gs); return ts - beta[:, None] * gs[None, :]


def rts(z):
    n = z.shape[0]; s = z.sum(0); s2 = (z * z).sum(0); return 0.5 * (s ** 2 - s2) / (n * (n - 1) / 2)


def edgewise_sd(z):
    T = z.shape[1]; z2 = z * z; m1 = z @ z.T / T; m2 = z2 @ z2.T / T
    var = (m2 - m1 ** 2) * T / (T - 1); iu = np.triu_indices(z.shape[0], 1); return float(np.sqrt(np.clip(var[iu], 0, None)).mean())


def windows(ts, onsets, types, lag, L):
    T = ts.shape[1]; out = {}
    for on, ty in zip(onsets, types):
        s0 = int(np.floor((on - DUMMY * TR) / TR)) + lag
        if s0 < 0 or s0 + L > T: continue
        out.setdefault(ty, []).append(ts[:, s0:s0 + L])
    return {k: np.stack(v) for k, v in out.items()}


def contrast_run(raw, gs, nuis, fd, onsets, types, L_main, extra_L=None):
    """raw parcels x post-dummy volumes; nuis 24 motion + WM + CSF; returns rows for one run."""
    T = raw.shape[1]; t = np.linspace(-1, 1, T); trend = np.column_stack([t, t ** 2]); rows = []
    for gsr in ("none", "gsr"):
        g_ = [gs] if gsr == "gsr" else []
        base = regress_gs(raw, gs) if gsr == "gsr" else raw
        parts = {"nuisance": [trend, nuis] + g_, "trend": [trend] + g_, "motion24": [nuis[:, :24]] + g_, "wmcsf": [nuis[:, 24:]] + g_}
        clean = {k: regress(raw, np.column_stack(v)) for k, v in parts.items()}
        for lag in (0, 2):
            for var in VARIANTS:
                for L in [L_main] + ([extra_L] if extra_L and var in ("base", "nuisance") else []):
                    W = windows(clean["nuisance"] if var == "both" else clean.get(var, base), onsets, types, lag, L)
                    for cond, w in W.items():
                        if var in ("evoked", "both"): w = w - w.mean(0, keepdims=True)
                        cat = zscore(np.concatenate(list(w), 1))
                        rows.append(dict(gsr=gsr, lag=lag, variant=var, window=L, norm="cond", cond=cond, n_blocks=w.shape[0], em_sync=rts(cat).std(ddof=1), em_edge=edgewise_sd(cat)))
            # run normalization and amplitude: within-block variance and variance over the concatenated windows
            W = windows(zscore(base), onsets, types, lag, L_main)
            F = windows(fd[None, :], onsets, types, lag, L_main)
            for cond, w in W.items():
                cat = np.concatenate(list(w), 1)
                rows.append(dict(gsr=gsr, lag=lag, variant="base", window=L_main, norm="run", cond=cond, n_blocks=w.shape[0], em_sync=rts(cat).std(ddof=1), em_edge=edgewise_sd(cat),
                                 amp_within=w.var(2, ddof=1).mean(), amp_concat=cat.var(1, ddof=1).mean(), fd=np.nanmean(F[cond])))
    return rows


def aomic_one(f):
    d = np.load(f, allow_pickle=True)
    assert float(d["tr"]) == TR
    if not (np.isfinite(d["white_matter"].astype(float)).all() and np.isfinite(d["csf"].astype(float)).all()):   # PIOP2 sub-0226: white-matter signal missing; excluded from every variant
        print("excluded", d["dataset"], d["subject"], flush=True); return []
    M = np.nan_to_num(np.column_stack([d[k] for k in MOTION]).astype(float)); dM = np.vstack([np.zeros((1, 6)), np.diff(M, axis=0)])
    nuis = np.column_stack([M, dM, M ** 2, dM ** 2, d["white_matter"].astype(float), d["csf"].astype(float)])[DUMMY:]
    ty = d["ev_type"].astype(str); on = d["ev_onset"].astype(float); st = [i for i in range(len(ty)) if i == 0 or ty[i] != ty[i - 1]]
    rows = contrast_run(d["ts400"].astype(float)[:, DUMMY:], d["global_signal"].astype(float)[DUMMY:], nuis, np.nan_to_num(d["framewise_displacement"].astype(float))[DUMMY:], on[st], ty[st], 15, 9)
    return [r | dict(dataset=str(d["dataset"]), subject=str(d["subject"])) for r in rows]


def bis_one(arg):
    sid, ses = arg; B = ROOT / "fMRIPrep_BIDS"; s = f"sub-{sid:02d}"
    conf = pd.read_csv(B / f"results/{s}/ses-S{ses}/func/{s}_ses-S{ses}_task-picrate_desc-confounds_timeseries.tsv", sep="\t").iloc[DUMMY:]
    ev = pd.read_csv(B / f"{s}/func/{s}_ses-S{ses}_task-picrate_events.tsv", sep="\t")
    NUIS = MOTION + [m + "_derivative1" for m in MOTION] + [m + "_power2" for m in MOTION] + [m + "_derivative1_power2" for m in MOTION] + ["white_matter", "csf"]
    raw = np.load(B / f"parcellation_multires/{s}/{s}_S{ses}_schaefer400.npy").astype(float)[:, DUMMY:]
    rows = contrast_run(raw, conf["global_signal"].to_numpy(), conf[NUIS].fillna(0).to_numpy(), conf["framewise_displacement"].fillna(0).to_numpy(), ev.onset.to_numpy(), ev.trial_type.to_numpy(), 9)
    return [r | dict(sid=sid, run=f"S{ses}") for r in rows if r["norm"] == "cond"]


def signflip(x, B=10000):
    d = x.mean() / x.std(ddof=1); rng = np.random.default_rng(SEED)
    X = rng.choice([-1.0, 1.0], size=(B, len(x))) * x[None, :]; nd = X.mean(1) / X.std(1, ddof=1)
    return float(d), float((np.abs(nd) >= abs(d)).mean())


def d_ci(d, n):
    se = np.sqrt(1 / n + d ** 2 / (2 * n)); return d - 1.96 * se, d + 1.96 * se   # large-sample interval; n > 200 here


if __name__ == "__main__":
    bis_runs = [(int(p.name[4:]), s) for p in sorted((ROOT / "fMRIPrep_BIDS/parcellation_multires").glob("sub-*")) for s in (1, 2) if not (int(p.name[4:]) == 1 and s == 2)]
    with Pool(8) as pool:
        b = pd.DataFrame([r for rr in pool.map(bis_one, bis_runs) for r in rr])
        a = pd.DataFrame([r for rr in pool.map(aomic_one, sorted(glob.glob(str(ROOT / "AOMIC/parc/PIOP*/sub-*_task-emomatching.npz")))) for r in rr])
    # validity check against the released subject table
    rel = pd.read_csv(ROOT / "bis_edge_metastability/github/bis-edge-metastability/results/tables/control_analyses_subject.csv")
    rel = rel[(rel.blockset == "all") & rel.gsr.isin(["none", "gsr"])]
    m = b.merge(rel, on=["sid", "run", "gsr", "lag", "variant", "cond"], suffixes=("", "_rel"))
    val = dict(rows_released=len(rel), rows_matched=len(m), max_abs_diff_sync=float((m.em_sync - m.em_sync_rel).abs().max()), max_abs_diff_edge=float((m.em_edge - m.em_edge_rel).abs().max()))
    print("VALIDATION", val, flush=True); pd.Series(val).to_csv(OUT / "validation_vs_bis_release.csv")
    a.to_csv(OUT / "aomic_controls_subject.csv", index=False)
    res = []
    for ds, g0 in list(a.groupby("dataset")) + [("both", a)]:
        for (gsr, lag, var, L, norm), g in g0.groupby(["gsr", "lag", "variant", "window", "norm"], sort=False):
            p = g.pivot_table(index=["dataset", "subject"], columns="cond", values=[c for c in ("em_sync", "em_edge", "amp_within", "amp_concat", "fd") if g[c].notna().any()])
            for q in p.columns.levels[0]:
                x = (p[q]["emotion"] - p[q]["control"]).dropna().values; dd, pp = signflip(x); lo, hi = d_ci(dd, len(x))
                res.append(dict(dataset=ds, gsr=gsr, lag=lag, variant=var, window=L, norm=norm, measure=q, n=len(x), mean_delta=x.mean(), d=dd, ci_lo=lo, ci_hi=hi, p_perm=pp, frac_neg=(x < 0).mean()))
    r = pd.DataFrame(res); r.to_csv(OUT / "aomic_controls_summary.csv", index=False)
    # across participants: run-normalized edge-wise contrast against the condition differences in signal variance
    amp = []
    for gsr, lag in [(g, l) for g in ("none", "gsr") for l in (0, 2)]:
        q = a[(a.norm == "run") & (a.gsr == gsr) & (a.lag == lag)].pivot_table(index=["dataset", "subject"], columns="cond", values=["em_edge", "amp_concat", "amp_within"])
        dl = {k: q[k]["emotion"] - q[k]["control"] for k in ("em_edge", "amp_concat", "amp_within")}
        amp.append(dict(gsr=gsr, lag=lag, n=len(q), r_edge_amp_concat=np.corrcoef(dl["em_edge"], dl["amp_concat"])[0, 1], r_edge_amp_within=np.corrcoef(dl["em_edge"], dl["amp_within"])[0, 1]))
    pd.DataFrame(amp).to_csv(OUT / "aomic_amplitude_correlation.csv", index=False); print(pd.DataFrame(amp).round(3).to_string(index=False))
    print("blocks per condition", a[a.norm == "cond"].n_blocks.value_counts().to_dict())
    key = r[(r.gsr == "gsr") & (r.variant == "nuisance") & (r.window == 15) & (r.norm == "cond") & (r.measure == "em_sync")]
    print("COMPARISON OF INTEREST\n", key.drop(columns=["gsr", "variant", "window", "norm", "measure"]).round(3).to_string(index=False))
    print(r[(r.dataset == "both") & (r.norm == "cond") & (r.window == 15) & (r.measure.isin(["em_sync", "em_edge"]))].pivot_table(index=["measure", "gsr", "variant"], columns="lag", values="d").round(2).to_string())
    print("window 9, both\n", r[(r.dataset == "both") & (r.window == 9) & (r.measure == "em_sync")][["gsr", "variant", "lag", "d", "ci_lo", "ci_hi", "p_perm"]].round(3).to_string(index=False))
    print("run normalized, both\n", r[(r.dataset == "both") & (r.norm == "run")][["gsr", "lag", "measure", "d", "p_perm"]].round(3).to_string(index=False))
