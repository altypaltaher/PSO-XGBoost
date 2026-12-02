"""Revision 2 (Reviewer 4): additional competitors on the first-repetition folds, same FIT data as train_v2.py.
CatBoost (default settings, 500 iterations), Balanced Random Forest and EasyEnsemble (imbalanced-learn) and a multilayer
perceptron (two hidden layers, quantile-normalised inputs, early stopping). App score = mean flow probability.
Writes results/revision2/EXTRA_MODELS_folds.csv."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.environ.get("TRIAGE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.neural_network import MLPClassifier
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from train_v2 import load
OUT = ROOT + "/results/revision2/"; os.makedirs(OUT, exist_ok=True)

def models(seed):
    return {"CatBoost": CatBoostClassifier(iterations=500, random_seed=seed, verbose=0, thread_count=2),
            "Balanced RF": BalancedRandomForestClassifier(n_estimators=300, sampling_strategy="all", replacement=True, bootstrap=False, random_state=seed, n_jobs=2),
            "EasyEnsemble": EasyEnsembleClassifier(n_estimators=10, random_state=seed, n_jobs=2),
            "MLP": make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed),
                                 MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=300, random_state=seed))}
rows = []
for ds in ("andmal", "aagm"):
    X, y, g, fam, cols = load(ds, "main")
    outer = (StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g) if ds == "andmal" else StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    for f, (tr, te) in enumerate(outer):
        seed = 42 + f; proto = "app" if ds == "andmal" else "flow"
        z = np.load(f"{ROOT}/predictions/{ds}_{proto}_main_r0_f{f}_full.npz", allow_pickle=True)
        if ds == "andmal":
            a, b = next(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(X[tr], y[tr], g[tr]))
            trn, _ = train_test_split(tr[a], test_size=.2, random_state=seed, stratify=y[tr[a]])
        else:
            trn, _ = train_test_split(tr, test_size=.25, random_state=seed, stratify=y[tr])
        assert (np.sort(te) == np.sort(z["idx_te"])).all()
        P = {"PSO-XGBoost": z["te__PSO-XGBoost"], "XGBoost": z["te__XGBoost"]}
        for name, m in models(seed).items():
            t = time.time(); P[name] = m.fit(X[trn], y[trn]).predict_proba(X[te])[:, 1]
            print(ds, f, name, f"{time.time() - t:.0f}s", flush=True)
        for name, p in P.items():
            r = dict(dataset=ds, fold=f, model=name, flow_auc=roc_auc_score(y[te], p))
            if ds == "andmal":
                gg = pd.DataFrame({"a": g[te], "y": y[te], "p": p}).groupby("a").agg(y=("y", "first"), s=("p", "mean"))
                r["app_auc"] = roc_auc_score(gg.y, gg.s)
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT + "EXTRA_MODELS_folds.csv", index=False)
print("DONE")
