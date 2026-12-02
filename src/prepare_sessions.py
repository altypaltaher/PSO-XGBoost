"""Revision 2: rebuilds the CICAndMal2017 app-level pipeline of prepare_cicandmal_app.py, row for row, while keeping the
flow identifiers (Timestamp, Source/Destination IP) in a side table. It writes
  sessions_chrono50.parquet : the first 50 de-duplicated flows of every app in timestamp order (features + time + remote IP)
  pool200.parquet           : the first 200 flows of every app in the same random order used for the K=20 sample
                              (so the K=20 dataset is its first 20 rows per app), with remote IP and protocol/port
  app_remote_ips.parquet    : unique (app, remote IP) pairs over all de-duplicated flows
and checks that the first 20 pool rows per app reproduce data/cicandmal_app_K20.parquet exactly.
Usage: python prepare_sessions.py <Data dir> <out dir>"""
import os as _os
ROOT = _os.environ.get("TRIAGE_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, os, ipaddress, numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
ID = {"flow id", "source ip", "destination ip", "timestamp"}; frames, side = [], []; cols = None

def private(ip):
    try: return ipaddress.ip_address(ip).is_private
    except ValueError: return False

for f in sorted(glob.glob(os.path.join(root, "*", "*", "*.csv"))):
    cat, fam, fn = f.split(os.sep)[-3:]
    d = pd.read_csv(f, low_memory=False); d.columns = d.columns.str.strip()
    s = pd.DataFrame({"ts": d["Timestamp"].astype(str), "src": d["Source IP"].astype(str), "dst": d["Destination IP"].astype(str)})
    d = d.drop(columns=[c for c in d.columns if c.lower() in ID or c == "Label"])
    if cols is None: cols = list(d.columns)
    d = d.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
    d["app"], d["family"], d["category"] = fn.replace(".pcap_ISCX.csv", ""), fam, cat
    d["date"] = fn[:10]; d["y"] = np.int8(cat != "Benign")
    for c in ("app", "family", "category", "date"): d[c] = d[c].astype("category")
    frames.append(d); side.append(s)
D = pd.concat(frames, ignore_index=True); del frames
S_ = pd.concat(side, ignore_index=True); del side
for c in ("app", "family", "category", "date"): D[c] = D[c].astype("category")
feat = cols; main = [c for c in feat if c not in ("Source Port", "Destination Port")]
h = pd.util.hash_pandas_object(D[main], index=False).to_numpy()
key = pd.DataFrame({"h": h, "y": D.y.to_numpy()})
dup = key.duplicated(subset=["h", "y"]).to_numpy()
nl = key[~dup].groupby("h").y.nunique(); bad = set(nl[nl > 1].index)
conf = np.isin(h, list(bad)); keep = ~dup & ~conf
D = D[keep].reset_index(drop=True); S_ = S_[keep].reset_index(drop=True)
print("kept flows", len(D), flush=True)
# remote endpoint = the non-private address of the flow (the device side is private in the capture testbed)
uniq = pd.unique(pd.concat([S_.src, S_.dst]))
pv = {ip: private(ip) for ip in uniq}
sp, dp = S_.src.map(pv).to_numpy(), S_.dst.map(pv).to_numpy()
S_["remote"] = np.where(sp & ~dp, S_.dst, np.where(dp & ~sp, S_.src, S_.dst))
S_["t"] = pd.to_datetime(S_.ts, dayfirst=True, errors="coerce", format="mixed")
print("unparsed timestamps", int(S_.t.isna().sum()), flush=True)
D["remote"] = S_.remote.to_numpy(); D["t"] = S_.t.to_numpy(); del S_
D["app"] = D["app"].astype(str)
D[["app", "remote"]].drop_duplicates().to_parquet(out + "/app_remote_ips.parquet")
if len(sys.argv) > 3 and sys.argv[3] == "all":   # every de-duplicated flow with its timestamp (time-horizon analysis)
    A = D.drop(columns=["family", "category", "date", "remote"]); A.to_parquet(out + "/flows_all.parquet"); del A
    print("flows_all written", flush=True); sys.exit(0)
# chronological sessions: first 50 flows per app in timestamp order (stable sort keeps file order for ties)
C = D.sort_values(["app", "t"], kind="mergesort")
C = C[C.groupby("app").cumcount() < 50].copy()
for c in ("family", "category", "date"): C[c] = C[c].astype(str)
C.reset_index(drop=True).to_parquet(out + "/sessions_chrono50.parquet")
# same random order as prepare_cicandmal_app.py
R = D.sample(frac=1, random_state=42).reset_index(drop=True)
P = R[R.groupby("app", observed=True).cumcount() < 200].copy()
for c in ("family", "category", "date"): P[c] = P[c].astype(str)
P.reset_index(drop=True).to_parquet(out + "/pool200.parquet")
# check: first 20 per app reproduce the K=20 dataset
K20 = pd.read_parquet(ROOT + "/data/cicandmal_app_K20.parquet")
Q = P[P.groupby("app").cumcount() < 20].reset_index(drop=True)
fc = [c for c in K20.columns if c not in ("app", "family", "category", "date", "y")]
same = (len(Q) == len(K20)) and np.allclose(Q[fc].fillna(-1).to_numpy(np.float64), K20[fc].fillna(-1).to_numpy(np.float64)) \
       and (Q.app.to_numpy() == K20.app.to_numpy()).all()
print("K20 reproduced exactly:", same, len(Q), len(K20), flush=True)
print("sessions", C.shape, "pool", P.shape, "apps", P.app.nunique(), flush=True)
