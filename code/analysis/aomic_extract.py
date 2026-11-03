"""AOMIC PIOP1 (ds002785) and PIOP2 (ds002790): stream each subject from OpenNeuro S3, parcellate the fMRIPrep
MNI152NLin2009cAsym preprocessed BOLD with Schaefer 2018 (400 and 200, 7 networks; templateflow atlas in the same space),
keep fMRIPrep confounds, events and physiology, delete the NIfTI. One .npz per subject x run.

usage: python aomic_extract.py <out_dir> [--datasets ds002785 ds002790] [--tasks emomatching restingstate] [--limit N]
"""
import argparse, gzip, json, subprocess, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
from nilearn.maskers import NiftiLabelsMasker
import templateflow.api as tf

DS = {"ds002785": "PIOP1", "ds002790": "PIOP2"}
ACQ = {("ds002785", "emomatching"): "seq", ("ds002785", "restingstate"): "mb3", ("ds002790", "emomatching"): "seq", ("ds002790", "restingstate"): "seq"}
CONF_KEEP = ["global_signal", "csf", "white_matter", "framewise_displacement", "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
S3 = "s3://openneuro.org"


def s3cp(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", src, str(dst)], capture_output=True, text=True)
    return r.returncode == 0 and dst.exists()


def s3ls_subjects(ds):
    out = subprocess.run(["aws", "s3", "ls", "--no-sign-request", f"{S3}/{ds}/"], capture_output=True, text=True).stdout
    return sorted(l.split()[-1].rstrip("/") for l in out.splitlines() if "PRE sub-" in l)


def maskers():
    m = {}
    for n in (400, 200):
        atlas = tf.get("MNI152NLin2009cAsym", resolution=2, atlas="Schaefer2018", desc=f"{n}Parcels7Networks", suffix="dseg", extension=".nii.gz")
        m[n] = NiftiLabelsMasker(labels_img=str(atlas), labels=None, standardize=False, detrend=False, resampling_target="data", strategy="mean")
        m[n].fit()
    return m


def physio_per_tr(tsv_gz, js, n_vol, tr):
    """RV (6-s window SD of the belt), HR from pulse peaks, per volume. Physio time = StartTime + i/fs (BIDS)."""
    from scipy.signal import find_peaks, butter, filtfilt
    meta = json.load(open(js)); fs = float(meta["SamplingFrequency"]); t0 = float(meta.get("StartTime", 0.0)); cols = meta["Columns"]
    x = pd.read_csv(tsv_gz, sep="\t", header=None, names=cols, compression="gzip")
    t = t0 + np.arange(len(x)) / fs; t_tr = (np.arange(n_vol) + 0.5) * tr
    resp = x["respiratory"].to_numpy(float); card = x["cardiac"].to_numpy(float)
    out = {}
    idx = np.searchsorted(t, t_tr); w = int(3 * fs)
    out["rv"] = np.array([resp[max(0, i - w):i + w].std() if 0 < i < len(resp) else np.nan for i in idx])
    try:
        b, a = butter(2, [0.5 / (fs / 2), 3.0 / (fs / 2)], btype="band"); p = filtfilt(b, a, card - np.nanmean(card))
        bt, _ = find_peaks(p, distance=int(0.33 * fs), prominence=np.nanstd(p) * 0.5)
        hr = 60.0 / np.diff(t[bt]); out["hr"] = np.interp(t_tr, t[bt], np.r_[hr[0], hr]) if len(bt) > 10 else np.full(n_vol, np.nan)
        out["n_beats"] = len(bt)
    except Exception:
        out["hr"] = np.full(n_vol, np.nan); out["n_beats"] = 0
    return out


def process(ds, sub, task, out, mk, tmp):
    acq = ACQ[(ds, task)]; base = f"{sub}_task-{task}_acq-{acq}"
    dst = out / DS[ds] / f"{sub}_task-{task}.npz"
    if dst.exists(): return "done"
    fp = f"{S3}/{ds}/derivatives/fmriprep/{sub}/func/{base}"
    bold = tmp / f"{base}_bold.nii.gz"; conf = tmp / f"{base}_conf.tsv"
    if not s3cp(f"{fp}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz", bold): return "no bold"
    if not s3cp(f"{fp}_desc-confounds_regressors.tsv", conf): bold.unlink(); return "no confounds"
    res = {"dataset": DS[ds], "subject": sub, "task": task}
    img = nib.load(str(bold)); tr = float(img.header.get_zooms()[3]); n_vol = img.shape[3]; res["tr"] = tr; res["n_vol"] = n_vol
    for n, m in mk.items(): res[f"ts{n}"] = m.transform(img).T.astype(np.float32)          # (parcels, T)
    c = pd.read_csv(conf, sep="\t")
    for k in CONF_KEEP:
        if k in c: res[k] = c[k].to_numpy(float)
    raw = f"{S3}/{ds}/{sub}/func/{base}"
    ev = tmp / f"{base}_events.tsv"
    if task != "restingstate" and s3cp(f"{raw}_events.tsv", ev):
        e = pd.read_csv(ev, sep="\t"); res["ev_onset"] = e.onset.to_numpy(float); res["ev_duration"] = e.duration.to_numpy(float); res["ev_type"] = e.trial_type.astype(str).to_numpy()
    ph, pj = tmp / f"{base}_physio.tsv.gz", tmp / f"{base}_physio.json"
    if s3cp(f"{raw}_recording-respcardiac_physio.tsv.gz", ph) and s3cp(f"{raw}_recording-respcardiac_physio.json", pj):
        try: res.update({f"physio_{k}": v for k, v in physio_per_tr(ph, pj, n_vol, tr).items()})
        except Exception as e: res["physio_error"] = str(e)
    dst.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(dst, **res)
    for f in (bold, conf, ev, ph, pj):
        if f.exists(): f.unlink()
    return f"ok T={n_vol} TR={tr}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--datasets", nargs="+", default=list(DS)); ap.add_argument("--tasks", nargs="+", default=["emomatching", "restingstate"])
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--subjects", nargs="+", default=None)
    a = ap.parse_args(); out = Path(a.out); tmp = out / "_tmp"; tmp.mkdir(parents=True, exist_ok=True); mk = maskers()
    log = open(out / "extract.log", "a")
    for ds in a.datasets:
        subs = a.subjects or s3ls_subjects(ds)
        if a.limit: subs = subs[:a.limit]
        for sub in subs:
            for task in a.tasks:
                t0 = time.time(); status = process(ds, sub, task, out, mk, tmp)
                line = f"{DS[ds]} {sub} {task} {status} {time.time() - t0:.0f}s"; print(line, flush=True); log.write(line + "\n"); log.flush()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
