"""Individual differences behind H2 and H3 (Supplementary Tables S22-S25 of the CABN version).

S22  H2: the four individualism-collectivism subscales against Delta-EM, before and after scanning, max-statistic
     permutation over the four subscales of each time point; perceived vulnerability to disease (PVD) reported
     alongside, outside the H2 family.
S23  The four subscales (before scanning) against within-network Delta-EM, max-statistic permutation over the 28 tests.
S24  Delta-EM by sex: global and within-network, independent-samples t, BH-FDR across the seven networks.
S25  In-scanner ratings (infection minus neutral) and PVD by sex.

Run 1, main analysis (no GSR, window at block onset, normalization within condition), n = 44.
Writes results/tables/individual_differences_S22.csv ... _S25.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data"; T = ROOT / "results" / "tables"
SEED, NPERM = 20260911, 20000

g = pd.read_csv(D / "edge_metastability" / "global_S1.csv"); ids = g.SubjectID.tolist(); y = g.Delta.values
sex = pd.read_csv(D / "participants.csv").set_index("SubjectID").loc[ids, "Sex"].values
nd = pd.read_csv(D / "edge_metastability" / "network_delta_sync_none_lag0_S1.csv", index_col=0).loc[ids]
q = pd.read_csv(D / "questionnaires" / "scores.csv").set_index("SubjectID").loc[ids]
cond = pd.read_csv(D / "example" / "sub-01_ses-S1_task-picrate_events.tsv", sep="\t").trial_type.values  # block order is fixed
r_ = pd.read_csv(D / "ratings" / "block_ratings.csv"); r_ = r_[r_.session == 1].copy(); r_["cond"] = cond[r_.order.values]
m_ = r_.groupby(["sid", "cond"])[["disgust", "fear", "infect"]].mean().unstack("cond")
RD = pd.DataFrame({k: m_[(k, "infection")] - m_[(k, "neutral")] for k in ["disgust", "fear", "infect"]}).reindex(ids)

NETS = list(nd.columns)
SC = ["HI", "VI", "HC", "VC"]
F, M = sex == "F", sex == "M"


def zc(a):
    a = np.asarray(a, float); return (a - a.mean(0)) / a.std(0, ddof=1)


def maxstat(X, Y):
    """Pearson r for every predictor x outcome pair; family-wise p from the permutation maximum |r| over all pairs.
    Delta-EM (the outcome) is shuffled."""
    X, Y = np.atleast_2d(np.asarray(X, float).T).T, np.atleast_2d(np.asarray(Y, float).T).T
    n = len(X); Xz, Yz = zc(X), zc(Y); R = Xz.T @ Yz / (n - 1)
    rng = np.random.default_rng(SEED); mx = np.empty(NPERM)
    for b in range(NPERM):
        mx[b] = np.abs(Xz.T @ Yz[rng.permutation(n)] / (n - 1)).max()
    P = np.array([[stats.pearsonr(X[:, i], Y[:, j])[1] for j in range(Y.shape[1])] for i in range(X.shape[1])])
    FW = np.array([[(mx >= abs(R[i, j])).mean() for j in range(Y.shape[1])] for i in range(X.shape[1])])
    return R, P, FW


# S22
rows = []
for t in ["pre", "post"]:
    cols = [f"{k}_{t}" for k in SC]
    R, P, FW = maxstat(q[cols].values, y)
    for i, k in enumerate(SC):
        rho, prho = stats.spearmanr(q[cols[i]], y)
        rows.append(dict(scale=k, time=t, r=R[i, 0], p=P[i, 0], p_maxstat=FW[i, 0], rho=rho, p_spearman=prho))
for t in ["pre", "post"]:
    r, p = stats.pearsonr(q[f"PVD_{t}"], y); rho, prho = stats.spearmanr(q[f"PVD_{t}"], y)
    rows.append(dict(scale="PVD", time=t, r=r, p=p, p_maxstat=np.nan, rho=rho, p_spearman=prho))
pd.DataFrame(rows).to_csv(T / "individual_differences_S22.csv", index=False)

# S23
R, P, FW = maxstat(q[[f"{k}_pre" for k in SC]].values, nd[NETS].values)
pd.DataFrame([dict(scale=k, network=n, r=R[i, j], p=P[i, j], p_maxstat=FW[i, j])
              for i, k in enumerate(SC) for j, n in enumerate(NETS)]).to_csv(T / "individual_differences_S23.csv", index=False)


# S24
def sexrow(lab, v):
    w, m = v[F], v[M]; t, p = stats.ttest_ind(w, m)
    return dict(measure=lab, mean_women=w.mean(), sd_women=w.std(ddof=1), d_women=w.mean() / w.std(ddof=1),
                mean_men=m.mean(), sd_men=m.std(ddof=1), d_men=m.mean() / m.std(ddof=1), t=t, p=p)


rows = [sexrow("global", y)] + [sexrow(n, nd[n].values) for n in NETS]
s24 = pd.DataFrame(rows); s24["q_bh"] = np.nan
s24.loc[1:, "q_bh"] = multipletests(s24.p.values[1:], method="fdr_bh")[1]
s24.to_csv(T / "individual_differences_S24.csv", index=False)

# S25
rows = [sexrow(f"rating_{k}_inf_minus_neu", RD[k].values) for k in ["disgust", "fear", "infect"]]
rows += [sexrow(f"PVD_{t}", q[f"PVD_{t}"].values.astype(float)) for t in ["pre", "post"]]
pd.DataFrame(rows).drop(columns=["d_women", "d_men"]).to_csv(T / "individual_differences_S25.csv", index=False)
print("wrote", ", ".join(f"individual_differences_S{k}.csv" for k in (22, 23, 24, 25)))
