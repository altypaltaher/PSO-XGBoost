"""Revision 2 analyses (Future Internet, futureinternet-4722996). Run after train_v2.py, prepare_sessions.py
(with and without the 'all' option) and shift_v2.py {temporal,category,family,clean}. Writes results/revision2/*.csv.

Blocks
  ID        application identity audit (2112 files -> 2099 identities) and app AUC without cross-partition twins
  SAMEDAY   same-day benign-malicious pair ROC-AUC on the 8 mixed capture days (+ per-day counts), with/without Init_Win
  BENIGN_PERIOD  benign-only classifier of capture period (diagnostic of capture-environment signal)
  SENS      cost sensitivity grid (864 settings) and corrected tests cost-window vs symmetric / none
  TUNERS    PSO/RS/TPE/default XGBoost on the same five folds (repetition 1), paired corrected CIs and TOST (+-0.025)
  CHRONO    first-k flows in order of arrival; HORIZON all flows up to a time horizon; HORIZON_matched retraining
  BACKGROUND_existing  share of background flows and scoring without them (no retraining)
  SHIFT     family / category / temporal / background-removed metrics (AUC, ECE, cost, conformal coverage)
"""
import os, sys, re, json
ROOT = os.environ.get("TRIAGE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, xgboost as xgb, ipaddress
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from analysis_lib import platt, f1_thr, window_error, window_sym, ece, selective, mondrian
from train_v2 import load, make
from shift_v2 import ident
OUT = ROOT + "/results/revision2/"; os.makedirs(OUT, exist_ok=True)
df = pd.read_parquet(ROOT + "/data/cicandmal_app_K20.parquet"); APP = df.app.to_numpy()
apps = df.groupby("app").agg(y=("y", "first"), date=("date", "first")).reset_index(); apps["id"] = apps.app.map(ident)
id_of = dict(zip(apps.app, apps.id)); dupids = set(apps.id[apps.id.duplicated(keep=False)])
X, yv, gv, famv, cols = load("andmal", "main")
outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, yv, gv))
P = lambda r, f, feats="main", m="full": np.load(f"{ROOT}/predictions/andmal_app_{feats}_r{r}_f{f}_{m}.npz", allow_pickle=True)
def appagg(app, y, p): return pd.DataFrame({"app": app, "y": y, "p": p}).groupby("app").agg(y=("y", "first"), s=("p", "mean"))
def ctest(d, rho=.25):
    d = np.asarray(d); J = len(d); m = d.mean(); s2 = d.var(ddof=1)
    if s2 == 0: return dict(diff=m, lo=m, hi=m, p=1.0, dz=0.0)
    se = np.sqrt((1 / J + rho) * s2); h = stats.t.ppf(.975, J - 1) * se
    return dict(diff=m, lo=m - h, hi=m + h, p=2 * stats.t.sf(abs(m / se), J - 1), dz=m / np.sqrt(s2))

# ---------------------------------------------------------------- ID
rows = []
for r in range(3):
    for f in range(5):
        z = P(r, f); te = set(APP[z["idx_te"]]); cal = set(APP[z["idx_cal"]])
        part = {a: "te" if a in te else "cal" if a in cal else "tr" for a in apps.app}
        leak = []
        for d in dupids:
            aa = apps.app[apps.id == d].tolist(); ps = [part[a] for a in aa]
            if "te" in ps and len(set(ps)) > 1: leak += [a for a in aa if part[a] == "te"]
        g = appagg(APP[z["idx_te"]], z["y_te"], z["te__PSO-XGBoost"]); gx = g[~g.index.isin(leak)]
        rows.append(dict(rep=r, fold=f, test_apps_with_twin_elsewhere=len(leak), auc_all=roc_auc_score(g.y, g.s), auc_excl=roc_auc_score(gx.y, gx.s)))
pd.DataFrame(rows).to_csv(OUT + "ID_audit.csv", index=False); apps.to_csv(OUT + "app_identity_map.csv", index=False)

# ---------------------------------------------------------------- SAMEDAY
dd = apps.groupby(["date", "y"]).size().unstack(fill_value=0); days = list(dd[(dd[0] > 0) & (dd[1] > 0)].index)
def scores(feats, r, mset):
    g = pd.concat([appagg(APP[P(r, f, feats, mset)["idx_te"]], P(r, f, feats, mset)["y_te"], P(r, f, feats, mset)["te__PSO-XGBoost"]) for f in range(5)])
    g["date"] = g.index.map(dict(zip(apps.app, apps.date))); return g
def wday(g):
    num = den = 0; per = []
    for d in days:
        h = g[g.date == d]; b = h.s[h.y == 0].to_numpy(); m = h.s[h.y == 1].to_numpy()
        c = (m[:, None] > b[None, :]).sum() + .5 * (m[:, None] == b[None, :]).sum(); num += c; den += len(b) * len(m)
        per.append(dict(date=d, n_benign=len(b), n_malicious=len(m), pairs=len(b) * len(m), auc=c / (len(b) * len(m))))
    return num / den, pd.DataFrame(per)
rows, per = [], []
for feats, reps, ms in [("main", [0, 1, 2], "full"), ("noinitwin", [0], "small")]:
    for r in reps:
        g = scores(feats, r, ms); w, pdd = wday(g); rng = np.random.default_rng(r); bs = []
        sub = g[g.date.isin(days)]
        for _ in range(1000):
            parts = [sub[(sub.date == d) & (sub.y == c)].sample(frac=1, replace=True, random_state=int(rng.integers(1e9))) for d in days for c in (0, 1)]
            bs.append(wday(pd.concat(parts))[0])
        rows.append(dict(features=feats, rep=r, within_day_auc=w, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), pooled=roc_auc_score(sub.y, sub.s)))
        if r == 0: per.append(pdd.assign(features=feats))
pd.DataFrame(rows).to_csv(OUT + "SAMEDAY.csv", index=False); pd.concat(per).to_csv(OUT + "SAMEDAY_perday.csv", index=False)

# ---------------------------------------------------------------- BENIGN_PERIOD
b = df[df.y == 0].reset_index(drop=True); bd = pd.to_datetime(b.date, format="%m_%d_%Y"); bid = b.app.map(ident).to_numpy()
lab = (bd > bd.groupby(b.app).first().median()).astype(int).to_numpy(); res = []
fc = [c for c in df.columns if c not in ("app", "family", "category", "date", "y", "Source Port", "Destination Port")]
for name, cc in (("main", fc), ("noinitwin", [c for c in fc if not c.startswith("Init_Win")])):
    Xb = b[cc].fillna(0).to_numpy(np.float32); a = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xb, lab, bid):
        m = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=.1, subsample=.8, eval_metric="logloss", random_state=42, n_jobs=1).fit(Xb[tr], lab[tr])
        g = appagg(b.app.iloc[te].to_numpy(), lab[te], m.predict_proba(Xb[te])[:, 1]); a.append(roc_auc_score(g.y, g.s))
    res.append(dict(features=name, app_auc=np.mean(a), sd=np.std(a, ddof=1)))
pd.DataFrame(res).to_csv(OUT + "BENIGN_PERIOD.csv", index=False)

# ---------------------------------------------------------------- SENS
def fold_data(r, f):
    z = P(r, f); gt, gc = appagg(APP[z["idx_te"]], z["y_te"], z["te__PSO-XGBoost"]), appagg(APP[z["idx_cal"]], z["y_cal"], z["cal__PSO-XGBoost"])
    fP = platt(gc.s.to_numpy(), gc.y.to_numpy()); qc = fP(gc.s.to_numpy()); return fP(gt.s.to_numpy()), gt.y.to_numpy(), qc, gc.y.to_numpy(), f1_thr(qc, gc.y.to_numpy())
def cost(qt, yt, thr, win, cfn, cfp, cr, a, w1, w0):
    d = np.zeros(len(qt), bool) if win is None else (qt >= win[0]) & (qt <= win[1]); yh = qt >= thr; W = np.where(yt == 1, w1, w0)
    fn = (W * (~d & ~yh & (yt == 1))).sum(); fp = (W * (~d & yh & (yt == 0))).sum(); dm = (W * (d & (yt == 1))).sum(); db = (W * (d & (yt == 0))).sum()
    return 1e4 * (cfn * fn + cfp * fp + cr * (dm + db) + (1 - a) * (cfn * dm + cfp * db)) / W.sum()
FD = {(r, f): fold_data(r, f) for r in range(3) for f in range(5)}; rows = []
for ratio in (1, 2, 5, 10, 20, 50):
    for cr in (0, .5, 1):
        for a in (1, .95, .9, .8):
            for wl in (.05, .1, .2, .3):
                for prev in ("sampled", .1, .01):
                    for (r, f), (qt, yt, qc, yc, thr) in FD.items():
                        w1, w0 = (1, 1) if prev == "sampled" else (prev / yt.mean(), (1 - prev) / (1 - yt.mean()))
                        c1, c0 = (1, 1) if prev == "sampled" else (prev / yc.mean(), (1 - prev) / (1 - yc.mean()))
                        for k, wn in {"cost_window": window_error(qc, yc, thr, wl, cfn=ratio * c1, cfp=c0), "error_window": window_error(qc, yc, thr, wl),
                                      "symmetric": window_sym(qc, thr, wl), "none": None}.items():
                            rows.append(dict(ratio=ratio, c_review=cr, analyst_acc=a, workload=wl, prevalence=str(prev), rep=r, fold=f, rule=k, cost=cost(qt, yt, thr, wn, ratio, 1, cr, a, w1, w0)))
SENS = pd.DataFrame(rows); SENS.to_csv(OUT + "SENS_folds.csv", index=False); keys = ["ratio", "c_review", "analyst_acc", "workload", "prevalence"]; out = []
for k, g in SENS.groupby(keys):
    p = g.pivot_table(index=["rep", "fold"], columns="rule", values="cost"); mm = p.mean(); ct = ctest(p.cost_window - p.symmetric); cn = ctest(p.cost_window - p.none)
    out.append(dict(zip(keys, k), **{f"mean_{c}": mm[c] for c in mm.index}, best_rule=mm.idxmin(), cw_minus_sym=ct["diff"], cw_sym_lo=ct["lo"], cw_sym_hi=ct["hi"],
                    cw_sym_p=ct["p"], cw_sym_dz=ct["dz"], cw_minus_none=cn["diff"], cw_none_lo=cn["lo"], cw_none_hi=cn["hi"], cw_none_p=cn["p"], sym_wins=int((p.symmetric < p.cost_window).sum())))
SS = pd.DataFrame(out); SS["cw_sym_p_holm"] = multipletests(SS.cw_sym_p, method="holm")[1]; SS.to_csv(OUT + "SENS_summary.csv", index=False)

# ---------------------------------------------------------------- TUNERS
rows = []
for f in range(5):
    z = P(0, f)
    for m in ("PSO-XGBoost", "RS-XGBoost", "TPE-XGBoost", "XGBoost"):
        g = appagg(APP[z["idx_te"]], z["y_te"], z[f"te__{m}"]); rows.append(dict(fold=f, model=m, app_auc=roc_auc_score(g.y, g.s)))
T5 = pd.DataFrame(rows).pivot(index="fold", columns="model", values="app_auc"); out = []
for a in ("RS-XGBoost", "TPE-XGBoost", "XGBoost"):
    d = (T5[a] - T5["PSO-XGBoost"]).to_numpy(); J = len(d); se = np.sqrt(1 / J + .25) * d.std(ddof=1); m = d.mean()
    out.append(dict(comparison=f"{a} - PSO-XGBoost", diff=m, sd=d.std(ddof=1), lo=m - stats.t.ppf(.975, J - 1) * se, hi=m + stats.t.ppf(.975, J - 1) * se,
                    p=2 * stats.t.sf(abs(m / se), J - 1), p_tost=max(stats.t.sf((m + .025) / se, J - 1), stats.t.cdf((m - .025) / se, J - 1))))
TC = pd.DataFrame(out); TC["p_holm"] = multipletests(TC.p, method="holm")[1]; TC.to_csv(OUT + "TUNERS_paired.csv", index=False)

# ---------------------------------------------------------------- CHRONO / HORIZON / HORIZON_matched (repetition 1 models refitted, identical to saved)
def refit(f):
    tr, te = outer[f]; seed = 42 + f; z = P(0, f)
    a, _ = next(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(X[tr], yv[tr], gv[tr]))
    trn, _ = train_test_split(tr[a], test_size=.2, random_state=seed, stratify=yv[tr[a]])
    return make("xgb", json.loads(str(z["info"]))["PSO-XGBoost"]["params"], seed).fit(X[trn], yv[trn]), set(gv[te]), set(gv[tr[a]]), z
C = pd.read_parquet(ROOT + "/sessions/sessions_chrono50.parquet"); C["t"] = pd.to_datetime(C.t)
C["rank"] = C.groupby("app").cumcount(); C["el"] = (C.t - C.groupby("app").t.transform("min")).dt.total_seconds()
A = pd.read_parquet(ROOT + "/sessions/flows_all.parquet", columns=["app", "t", "y"] + cols); A["t"] = pd.to_datetime(A.t)
A["el"] = (A.t - A.groupby("app").t.transform("min")).dt.total_seconds()
A.groupby("app").agg(el=("el", "max"), n=("el", "size"), y=("y", "first")).to_csv(OUT + "capture_durations.csv")
ch, hz, hm = [], [], []
for f in range(5):
    m, tea, fit, z = refit(f); Ct = C[C.app.isin(tea)].copy(); Ct["p"] = m.predict_proba(Ct[cols].fillna(0).to_numpy(np.float32))[:, 1]
    for k in (1, 2, 3, 5, 10, 15, 20, 30, 40, 50):
        g = Ct[Ct["rank"] < k].groupby("app").agg(y=("y", "first"), s=("p", "mean"), el=("el", "max"))
        ch.append(dict(fold=f, k=k, app_auc=roc_auc_score(g.y, g.s), median_elapsed_s=g.el.median()))
    At = A[A.app.isin(tea)][["app", "y", "el"] + cols]; At = At.assign(p=m.predict_proba(At[cols].fillna(0).to_numpy(np.float32))[:, 1])
    for T in (10, 30, 60, 120, 300, 600, 900, 1800, 3600, np.inf):
        g = At[At.el <= T].groupby("app").agg(y=("y", "first"), s=("p", "mean"), n=("p", "size"))
        hz.append(dict(fold=f, horizon_s=T, app_auc_all=roc_auc_score(g.y, g.s), median_flows=g.n.median()))
    for Tm in (300, 600):
        W = A[A.el <= Tm].sample(frac=1, random_state=42); W = W[W.groupby("app").cumcount() < 20]
        Xw, yw, gw = W[cols].fillna(0).to_numpy(np.float32), W.y.to_numpy().astype(int), W.app.to_numpy()
        itr, ite = np.where(np.isin(gw, list(fit)))[0], np.where(np.isin(gw, list(tea)))[0]
        mm = make("xgb", json.loads(str(z["info"]))["PSO-XGBoost"]["params"], 42 + f).fit(Xw[itr], yw[itr])
        g = appagg(gw[ite], yw[ite], mm.predict_proba(Xw[ite])[:, 1]); Aw = A[(A.el <= Tm) & A.app.isin(tea)]
        ga = appagg(Aw.app.to_numpy(), Aw.y.to_numpy(), mm.predict_proba(Aw[cols].fillna(0).to_numpy(np.float32))[:, 1])
        hm.append(dict(horizon_s=Tm, fold=f, app_auc_rand20=roc_auc_score(g.y, g.s), app_auc_allflows=roc_auc_score(ga.y, ga.s)))
pd.DataFrame(ch).to_csv(OUT + "CHRONO_folds.csv", index=False); pd.DataFrame(hz).to_csv(OUT + "HORIZON_folds.csv", index=False); pd.DataFrame(hm).to_csv(OUT + "HORIZON_matched_folds.csv", index=False)

# ---------------------------------------------------------------- BACKGROUND_existing
Pool = pd.read_parquet(ROOT + "/sessions/pool200.parquet", columns=["app", "y", "remote", "Source Port", "Destination Port"])
Q20 = Pool[Pool.groupby("app").cumcount() < 20].reset_index(drop=True); assert (Q20.app.to_numpy() == APP).all()
RIP = pd.read_parquet(ROOT + "/sessions/app_remote_ips.parquet")
def is_pub(ip):
    try: return not ipaddress.ip_address(ip).is_private
    except ValueError: return False
pub = {ip: is_pub(ip) for ip in Pool.remote.unique()}; rows = []
for f, (tr, te) in enumerate(outer):
    z = P(0, f); a, _ = next(StratifiedGroupKFold(4, shuffle=True, random_state=42 + f).split(X[tr], yv[tr], gv[tr]))
    fb = set(gv[tr[a]][yv[tr[a]] == 0]); cnt = RIP[RIP.app.isin(fb)].groupby("remote").app.nunique() / len(fb); bg = set(cnt[cnt >= .05].index)
    drop = (Q20.remote.isin(bg) | Q20["Destination Port"].isin([53, 123, 5353]) | Q20["Source Port"].isin([53, 123, 5353]) | ~Q20.remote.map(pub)).to_numpy()
    rows.append(dict(fold=f, n_bg_remotes=len(bg), bg_share_ben=drop[yv == 0].mean(), bg_share_mal=drop[yv == 1].mean()))
pd.DataFrame(rows).to_csv(OUT + "BACKGROUND_existing.csv", index=False)

# ---------------------------------------------------------------- SHIFT (family, category, temporal, background removed) + main for reference
def shift_metrics(fn):
    z = np.load(fn, allow_pickle=True)
    apps_all = np.load(fn.replace("andmal_clean_", "clean_").replace(".npz", "_apps.npy"), allow_pickle=True) if "app_te" in z.files else APP
    out = []
    for m in ("PSO-XGBoost", "XGBoost"):
        gt, gc = appagg(apps_all[z["idx_te"]], z["y_te"], z[f"te__{m}"]), appagg(apps_all[z["idx_cal"]], z["y_cal"], z[f"cal__{m}"])
        yt, st, yc, sc = gt.y.to_numpy(), gt.s.to_numpy(), gc.y.to_numpy(), gc.s.to_numpy(); fP = platt(sc, yc); qt, qc = fP(st), fP(sc); thr = f1_thr(qc, yc)
        r = dict(file=os.path.basename(fn), model=m, n_test_apps=len(gt), n_test_mal=int(yt.sum()), flow_auc=roc_auc_score(z["y_te"], z[f"te__{m}"]),
                 app_auc=roc_auc_score(yt, st), ece_platt=ece(yt, qt))
        for rule, win in (("none", None), ("cost_window", window_error(qc, yc, thr, .2, cfn=10)), ("symmetric", window_sym(qc, thr, .2))):
            s = selective(qt, yt, thr, win); r[f"cost_{rule}"] = s["cost_per10k"]; r[f"defer_{rule}"] = s["defer"]
        r.update(mondrian(sc, yc, st, yt, .05)); out.append(r)
    return out
SH = []
for name, files in [("main", [f"{ROOT}/predictions/andmal_app_main_r{r}_f{f}_full.npz" for r in range(3) for f in range(5)]),
                    ("family", [f"{ROOT}/predictions_shift/andmal_family_f{f}.npz" for f in range(5)]),
                    ("category", [f"{ROOT}/predictions_shift/andmal_category_f{f}.npz" for f in range(4)]),
                    ("temporal", [f"{ROOT}/predictions_shift/andmal_temporal_f0.npz"]),
                    ("clean", [f"{ROOT}/predictions_shift/andmal_clean_f{f}.npz" for f in range(5)])]:
    for fn in files: SH += [dict(protocol=name, **x) for x in shift_metrics(fn)]
SH = pd.DataFrame(SH); SH.to_csv(OUT + "SHIFT_folds.csv", index=False)
summ = []
for (pr, m), g in SH.groupby(["protocol", "model"]):
    km, nm, kb, nb = g.cov_mal_hits.sum(), g.n_mal.sum(), g.cov_ben_hits.sum(), g.n_ben.sum()
    lm, hmx = proportion_confint(km, nm, method="beta"); lb, hb = proportion_confint(kb, nb, method="beta")
    summ.append(dict(protocol=pr, model=m, folds=len(g), app_auc=g.app_auc.mean(), app_auc_sd=g.app_auc.std(ddof=1), ece_platt=g.ece_platt.mean(),
                     cost_none=g.cost_none.mean(), cost_cost_window=g.cost_cost_window.mean(), cost_symmetric=g.cost_symmetric.mean(),
                     cov_mal=km / nm, cov_mal_lo=lm, cov_mal_hi=hmx, cov_ben=kb / nb, cov_ben_lo=lb, cov_ben_hi=hb,
                     singleton=g.singleton.mean(), err_singleton=g.err_singleton.mean()))
pd.DataFrame(summ).to_csv(OUT + "SHIFT_summary.csv", index=False)
print("written to", OUT)
