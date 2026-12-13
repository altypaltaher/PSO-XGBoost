"""Revision 3 (second review round) analyses on CICAndMal2017, PSO-XGBoost, application level.
Run after: python src/train_v2.py andmal appid main {0,1,2} small
  THRESHOLD   F1-optimal vs cost-minimising threshold (chosen on CAL), alone and with each deferral rule
  BOOTSTRAP   stratified application bootstrap vs corrected repeated k-fold t intervals (repetition 1)
  MISATTRIB.  share of each test application's flows replaced by flows of other test applications
  IDENTITY    main protocol with folds grouped by application identity
Writes results/revision2/*.csv"""
import os, sys, glob, json
ROOT = os.environ.get("TRIAGE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
from analysis_lib import platt, f1_thr, window_error, window_sym, selective, ece, mondrian
from shift_v2 import ident
OUT = ROOT + "/results/revision2/"
df = pd.read_parquet(ROOT + "/data/cicandmal_app_K20.parquet", columns=["app", "y"]); APP = df.app.to_numpy()
def appagg(app, y, p): return pd.DataFrame({"app": app, "y": y, "p": p}).groupby("app").agg(y=("y", "first"), s=("p", "mean"))
def ct(d, rho=.25):
    d = np.asarray(d); J = len(d); m = d.mean(); se = np.sqrt((1 / J + rho) * d.var(ddof=1)); h = stats.t.ppf(.975, J - 1) * se
    return m, m - h, m + h, 2 * stats.t.sf(abs(m / se), J - 1), m / d.std(ddof=1)
def fold(r, f, model="PSO-XGBoost"):
    z = np.load(f"{ROOT}/predictions/andmal_app_main_r{r}_f{f}_full.npz", allow_pickle=True)
    gt, gc = appagg(APP[z["idx_te"]], z["y_te"], z[f"te__{model}"]), appagg(APP[z["idx_cal"]], z["y_cal"], z[f"cal__{model}"])
    fP = platt(gc.s.to_numpy(), gc.y.to_numpy())
    return fP(gt.s.to_numpy()), gt.y.to_numpy(), fP(gc.s.to_numpy()), gc.y.to_numpy(), gt.index.to_numpy()
def cost(qt, yt, thr, win, cfn, cfp=1, cr=.5, w1=1, w0=1):
    d = np.zeros(len(qt), bool) if win is None else (qt >= win[0]) & (qt <= win[1]); yh = qt >= thr; W = np.where(yt == 1, w1, w0)
    fn = (W * (~d & ~yh & (yt == 1))).sum(); fp = (W * (~d & yh & (yt == 0))).sum(); dd = (W * d).sum()
    return 1e4 * (cfn * fn + cfp * fp + cr * dd) / W.sum(), fn / (W * (yt == 1)).sum()
def costmin_thr(qc, yc, cfn, cfp=1, c1=1, c0=1):
    cand = np.unique(np.r_[qc, 0, 1]); return min(cand, key=lambda t: cfn * c1 * ((qc < t) & (yc == 1)).sum() + cfp * c0 * ((qc >= t) & (yc == 0)).sum())
FD = {(r, f): fold(r, f) for r in range(3) for f in range(5)}

# ---------------- THRESHOLD
rows = []
for ratio in (1, 2, 5, 10, 20, 50):
    for prev in ("sampled", "0.01"):
        for (r, f), (qt, yt, qc, yc, _) in FD.items():
            w1, w0 = (1, 1) if prev == "sampled" else (.01 / yt.mean(), .99 / (1 - yt.mean()))
            c1, c0 = (1, 1) if prev == "sampled" else (.01 / yc.mean(), .99 / (1 - yc.mean()))
            for tn, thr in (("F1", f1_thr(qc, yc)), ("cost-min (CAL)", costmin_thr(qc, yc, ratio, 1, c1, c0))):
                for rule, win in (("none", None), ("cost_window", window_error(qc, yc, thr, .2, cfn=ratio * c1, cfp=c0)), ("symmetric", window_sym(qc, thr, .2))):
                    c, fnr = cost(qt, yt, thr, win, ratio, w1=w1, w0=w0)
                    rows.append(dict(ratio=ratio, prevalence=prev, rep=r, fold=f, threshold=tn, thr=thr, rule=rule, cost=c, fnr_auto=fnr))
TH = pd.DataFrame(rows); TH.to_csv(OUT + "THRESHOLD_costmin_folds.csv", index=False)
P = TH.pivot_table(index=["ratio", "prevalence", "rep", "fold"], columns=["threshold", "rule"], values="cost"); out = []
for (ratio, prev), g in P.groupby(level=[0, 1]):
    F, C = "F1", "cost-min (CAL)"
    for k, v in {"costmin_none - F1_none": g[(C, "none")] - g[(F, "none")], "costmin_cw - costmin_none": g[(C, "cost_window")] - g[(C, "none")],
                 "costmin_sym - costmin_none": g[(C, "symmetric")] - g[(C, "none")], "costmin_cw - costmin_sym": g[(C, "cost_window")] - g[(C, "symmetric")]}.items():
        m, lo, hi, p, dz = ct(v); out.append(dict(ratio=ratio, prevalence=prev, comparison=k, diff=m, lo=lo, hi=hi, p=p, dz=dz))
TC = pd.DataFrame(out); TC["p_holm_within_setting"] = TC.groupby(["ratio", "prevalence"]).p.transform(lambda p: multipletests(p, method="holm")[1])
TC.to_csv(OUT + "THRESHOLD_costmin_tests.csv", index=False)

# ---------------- BOOTSTRAP (repetition 1, each application tested once)
rng = np.random.default_rng(2026); rows = []
for f in range(5):
    qt, yt, qc, yc, apps_ = FD[(0, f)]; thr = f1_thr(qc, yc)
    def per_item(win):
        d = np.zeros(len(qt), bool) if win is None else (qt >= win[0]) & (qt <= win[1]); yh = qt >= thr
        return 1e4 * (10 * (~d & ~yh & (yt == 1)) + (~d & yh & (yt == 0)) + .5 * d)
    rows.append(pd.DataFrame({"fold": f, "y": yt, "q": qt, "c_none": per_item(None), "c_cw": per_item(window_error(qc, yc, thr, .2, cfn=10)), "c_sym": per_item(window_sym(qc, thr, .2))}))
B = pd.concat(rows, ignore_index=True)
stat = lambda b: dict(auc=roc_auc_score(b.y, b.q), cw_sym=b.c_cw.mean() - b.c_sym.mean(), cw_none=b.c_cw.mean() - b.c_none.mean())
i1, i0 = np.where(B.y == 1)[0], np.where(B.y == 0)[0]
bs = pd.DataFrame([stat(B.iloc[np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]]) for _ in range(4000)])
res = {k: (v, np.percentile(bs[k], 2.5), np.percentile(bs[k], 97.5)) for k, v in stat(B).items()}
fd = B.groupby("fold").apply(lambda g: pd.Series({"cw_sym": g.c_cw.mean() - g.c_sym.mean(), "cw_none": g.c_cw.mean() - g.c_none.mean(), "auc": roc_auc_score(g.y, g.q)}))
for k in ("cw_sym", "cw_none", "auc"): res[k + "_corrected_t_5folds"] = ct(fd[k])[:3]
pd.DataFrame(res, index=["est", "lo", "hi"]).T.to_csv(OUT + "BOOTSTRAP_vs_corrected_t.csv")

# ---------------- MISATTRIBUTION
rows = []
for f in range(5):
    z = np.load(f"{ROOT}/predictions/andmal_app_main_r0_f{f}_full.npz", allow_pickle=True)
    T = pd.DataFrame({"app": APP[z["idx_te"]], "y": z["y_te"], "p": z["te__PSO-XGBoost"]})
    gc = appagg(APP[z["idx_cal"]], z["y_cal"], z["cal__PSO-XGBoost"]); fP = platt(gc.s.to_numpy(), gc.y.to_numpy()); qc = fP(gc.s.to_numpy()); yc = gc.y.to_numpy()
    thr = f1_thr(qc, yc); wc = window_error(qc, yc, thr, .2, cfn=10)
    for src, pool in (("benign apps", T[T.y == 0]), ("any apps", T)):
        for m in (0, .1, .2, .3, .5):
            for rep in range(5):
                rng = np.random.default_rng(1000 * f + rep + int(m * 100)); T2 = T.copy(); k = rng.random(len(T2)) < m
                T2.loc[k, "p"] = pool.sample(n=int(k.sum()), replace=True, random_state=int(rng.integers(1e9))).p.to_numpy()
                g = T2.groupby("app").agg(y=("y", "first"), s=("p", "mean")); qt = fP(g.s.to_numpy()); yt = g.y.to_numpy()
                rows.append(dict(fold=f, source=src, mix=m, rep=rep, app_auc=roc_auc_score(yt, g.s), cost_cw=cost(qt, yt, thr, wc, 10)[0], cost_none=cost(qt, yt, thr, None, 10)[0]))
pd.DataFrame(rows).to_csv(OUT + "MISATTRIBUTION_folds.csv", index=False)

# ---------------- IDENTITY-GROUPED MAIN PROTOCOL
IDN = np.array([ident(a) for a in APP]); rows = []
for fn in sorted(glob.glob(f"{ROOT}/predictions/andmal_appid_main_r*_f*_small.npz")):
    z = np.load(fn, allow_pickle=True); te, cal = z["idx_te"], z["idx_cal"]
    rest = set(IDN[np.setdiff1d(np.arange(len(APP)), np.r_[te, cal])])
    overlap = len(set(IDN[te]) & (rest | set(IDN[cal]))) + len(set(IDN[cal]) & rest)
    for m in ("PSO-XGBoost", "XGBoost", "LightGBM"):
        gt, gc = appagg(APP[te], z["y_te"], z[f"te__{m}"]), appagg(APP[cal], z["y_cal"], z[f"cal__{m}"])
        yt, st, yc, sc = gt.y.to_numpy(), gt.s.to_numpy(), gc.y.to_numpy(), gc.s.to_numpy(); fP = platt(sc, yc); qt, qc = fP(st), fP(sc); thr = f1_thr(qc, yc)
        r = dict(file=os.path.basename(fn), model=m, n_test=len(gt), n_mal=int(yt.sum()), app_auc=roc_auc_score(yt, st), flow_auc=roc_auc_score(z["y_te"], z[f"te__{m}"]),
                 ece_platt=ece(yt, qt), identity_overlap=overlap)
        for rule, win in (("none", None), ("cw", window_error(qc, yc, thr, .2, cfn=10)), ("sym", window_sym(qc, thr, .2))):
            s = selective(qt, yt, thr, win); r["cost_" + rule] = s["cost_per10k"]; r["fnr_" + rule] = s["fnr_auto"]
        r.update(mondrian(sc, yc, st, yt, .05)); rows.append(r)
pd.DataFrame(rows).to_csv(OUT + "IDENTITY_grouped_folds.csv", index=False)
print("written to", OUT)
