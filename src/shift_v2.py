"""Revision 2: evaluations under shift and with background flows removed (CICAndMal2017, app level, main features).

Usage: python shift_v2.py <protocol>
  family   : malware families held out. StratifiedGroupKFold(5) with group = malware family for malicious apps and
             application identity for benign apps, so no family appears in both training and test.
  category : leave-one-malware-category-out (4 folds). Test = every app of one category + one quarter of the benign
             identities; training = the other three categories + the other benign identities.
  temporal : within-class temporal holdout. For each class, the latest capture days holding >= 20% of that class's apps
             form the test set; training uses only earlier days.
  clean    : background flows removed. Same outer folds as repetition 1 of the main protocol. Flows whose remote
             address is contacted by >= 5% of the training benign apps, flows to DNS/NTP/mDNS ports (53, 123, 5353) and
             flows with no public remote address are dropped from every app (both classes); then at most 20 of the
             remaining flows per app are taken in the original random order.
Application identity = MD5 hash for malware, package name (capture-set prefix removed) for benign apps; 2,112 capture
files map to 2,099 identities (13 benign packages were captured in both the 2015 and 2016 benign sets).
Inside each training part: FIT/CAL split by identity (75/25), inner 3-fold CV grouped by identity, PSO-XGBoost with 48
configurations (as train_v2.py) and default XGBoost. In the clean protocol PSO-XGBoost is refitted with the
hyperparameters tuned for the same outer fold of the main protocol (no new search).
"""
import os as _os, sys
ROOT = _os.environ.get("TRIAGE_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import re, json, time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from train_v2 import search, make, defaults, load
OUT = Path(ROOT + "/predictions_shift"); OUT.mkdir(exist_ok=True)

def ident(a):
    m = re.search(r"([0-9a-f]{32})", a)
    return m.group(1) if m else re.sub(r"^\d\d_\d\d_\d{4}-be-\d{4}-(OK-(\d+-)?)?", "", a)

def outer_splits(proto, d, y, ids):
    if proto == "family":
        grp = np.where(y == 1, "F:" + d.family.to_numpy(), "B:" + ids)
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(d, y, grp)), grp
    if proto == "category":
        ben = np.where(y == 0)[0]; out = []
        bf = list(GroupKFold(4).split(ben, groups=ids[ben]))
        cats = sorted(d.category[y == 1].unique())
        for i, c in enumerate(cats):
            te = np.sort(np.concatenate([np.where(d.category.to_numpy() == c)[0], ben[bf[i][1]]]))
            tr = np.setdiff1d(np.arange(len(d)), te); out.append((tr, te))
        return out, cats
    if proto == "temporal":
        dt = pd.to_datetime(d.date, format="%m_%d_%Y"); te_mask = np.zeros(len(d), bool); info = {}
        for cls in (0, 1):
            a = d[y == cls].groupby("app").date.first(); ad = pd.to_datetime(a, format="%m_%d_%Y")
            days = sorted(ad.unique())[::-1]; chosen = []; n = 0
            for dd in days:
                chosen.append(dd); n += (ad == dd).sum()
                if n >= 0.2 * len(a): break
            cut = min(chosen); info[cls] = str(pd.Timestamp(cut).date()); te_mask |= (y == cls) & (dt >= cut).to_numpy()
        clash = te_mask & np.isin(ids, ids[~te_mask])          # identities also captured earlier: dropped from test
        info["dropped_test_apps_with_earlier_capture"] = int(d.app[clash].nunique()); te_mask &= ~clash
        tr = np.where(~(te_mask | clash))[0]
        return [(tr, np.where(te_mask)[0])], info

def run_fold(name, X, y, ids, tr, te, seed, extra=None, params=None):
    fn = OUT / f"{name}.npz"
    if fn.exists(): return
    t0 = time.time()
    a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(X[tr], y[tr], ids[tr]))
    trn, cal = tr[a], tr[b]
    assert not set(ids[te]) & set(ids[tr]) and not set(ids[cal]) & set(ids[trn])
    from sklearn.model_selection import StratifiedGroupKFold as SGK
    folds = list(SGK(3, shuffle=True, random_state=seed).split(X[trn], y[trn], ids[trn]))
    if params is None: p, best, hist = search("PSO", "xgb", X[trn], y[trn], folds, seed)
    else: p, best, hist = params, float("nan"), []          # clean protocol: hyperparameters tuned in the main protocol
    P = {}; m = make("xgb", p, seed).fit(X[trn], y[trn]); P["PSO-XGBoost"] = {"cal": m.predict_proba(X[cal])[:, 1], "te": m.predict_proba(X[te])[:, 1]}
    dx = defaults(seed)["XGBoost"].fit(X[trn], y[trn]); P["XGBoost"] = {"cal": dx.predict_proba(X[cal])[:, 1], "te": dx.predict_proba(X[te])[:, 1]}
    info = {"PSO-XGBoost": {"params": p, "inner_auc": 1 - best, "convergence_auc": [1 - h for h in hist], "minutes": (time.time() - t0) / 60}}
    save = {"models": np.array(list(P)), "info": json.dumps(info), "idx_cal": cal, "idx_te": te, "y_cal": y[cal], "y_te": y[te],
            "idx_trn": trn, "n_train": len(trn)}
    for mn in P:
        for k in P[mn]: save[f"{k}__{mn}"] = P[mn][k]
    if extra:
        for k, v in extra.items(): save[k] = v
    np.savez_compressed(fn, **save)
    print(f"{name}: train={len(trn)} cal={len(cal)} te={len(te)} inner={1 - best:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)

if __name__ == "__main__":
    proto = sys.argv[1]
    d = pd.read_parquet(ROOT + "/data/cicandmal_app_K20.parquet")
    X, y, g, fam, cols = load("andmal", "main"); ids = d.app.map(ident).to_numpy()
    if proto in ("family", "category", "temporal"):
        splits, info = outer_splits(proto, d, y, ids)
        print(proto, "splits", len(splits), info if proto != "family" else "", flush=True)
        for f, (tr, te) in enumerate(splits):
            run_fold(f"andmal_{proto}_f{f}", X, y, ids, tr, te, 42 + f)
    elif proto == "clean":
        P = pd.read_parquet(ROOT + "/sessions/pool200.parquet"); RIP = pd.read_parquet(ROOT + "/sessions/app_remote_ips.parquet")
        import ipaddress
        def is_pub(ip):
            try: return not ipaddress.ip_address(ip).is_private
            except ValueError: return False
        pub = {ip: is_pub(ip) for ip in P.remote.unique()}
        fc = [c for c in cols]
        outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))
        for f, (tr, te) in enumerate(outer):
            tr_apps = set(g[tr]); a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=42 + f).split(X[tr], y[tr], g[tr]))
            fit_ben = set(g[tr][a][y[tr][a] == 0]); nb = len(fit_ben)
            cnt = RIP[RIP.app.isin(fit_ben)].groupby("remote").app.nunique() / nb
            bg = set(cnt[cnt >= 0.05].index)
            port = P["Destination Port"].to_numpy(); sport = P["Source Port"].to_numpy()
            drop = P.remote.isin(bg).to_numpy() | np.isin(port, [53, 123, 5353]) | np.isin(sport, [53, 123, 5353]) | ~P.remote.map(pub).to_numpy()
            Q = P[~drop]; Q = Q[Q.groupby("app").cumcount() < 20].reset_index(drop=True)
            Xq = Q[fc].fillna(0).to_numpy(np.float32); yq = Q.y.to_numpy().astype(int); iq = Q.app.map(ident).to_numpy(); gq = Q.app.to_numpy()
            te_apps = set(g[te]); te_ids = set(iq[Q.app.isin(te_apps).to_numpy()])
            trq = np.where(~Q.app.isin(te_apps).to_numpy() & ~np.isin(iq, list(te_ids)))[0]   # twins of test identities left out of training
            teq = np.where(Q.app.isin(te_apps))[0]
            extra = {"app_te": gq[teq], "app_cal": None, "n_bg_remote": len(bg), "share_flows_dropped": drop.mean(),
                     "apps_left": Q.app.nunique(), "flows_left": len(Q)}
            extra = {k: v for k, v in extra.items() if v is not None}
            print(f"clean f{f}: background remotes {len(bg)}, pool flows dropped {drop.mean():.3f}, apps left {Q.app.nunique()} "
                  f"(benign {Q[Q.y == 0].app.nunique()}, malicious {Q[Q.y == 1].app.nunique()}), flows {len(Q)}", flush=True)
            np.save(OUT / f"clean_f{f}_apps.npy", gq)
            zp = np.load(ROOT + f"/predictions/andmal_app_main_r0_f{f}_full.npz", allow_pickle=True)
            run_fold(f"andmal_clean_f{f}", Xq, yq, iq, trq, teq, 42 + f, extra, params=json.loads(str(zp["info"]))["PSO-XGBoost"]["params"])
    print("DONE", proto, flush=True)
