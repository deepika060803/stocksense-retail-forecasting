"""Stricter test of new-product forecasting on REAL data.
- Products are split into a TUNING half and a TEST half (test half is only used once, at the end).
- New method: find products with similar NAMES (text), borrow their sales level, and blend it with the
  product's own first days. The neighbour count (k) and blend weight are learned on the tuning half only.
- It only counts as a win if it beats the best simple baseline on the test half with a margin larger than noise."""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from forecast import load
OBS_LIST, K_LIST, A_LIST, T0, T1 = [0, 3, 7, 14], [3, 5, 10, 20], np.linspace(0, 1, 11), 14, 44
p, s = load()
ser = {i: g.sort_values("sale_date").qty.to_numpy(float) for i, g in s.groupby("product_id")}
start = pd.to_datetime(s.sale_date).min(); launch = dict(zip(p.id, pd.to_datetime(p.launch_date)))
ids = [i for i, y in ser.items() if len(y) >= T1 and launch[i] > start + pd.Timedelta(days=30)]
if len(ids) < 30: ids = [i for i, y in ser.items() if len(y) >= T1]; print("Few true launches - using all products with enough history.")
names = dict(zip(p.id, p.name))
X = TfidfVectorizer(stop_words="english").fit_transform([names[i] for i in ids]); S = (X @ X.T).toarray(); np.fill_diagonal(S, -1)
tgt = np.array([np.log1p(ser[i][T0:T1].mean()) for i in ids])        # what we try to predict (log scale)
rng = np.random.default_rng(0); perm = rng.permutation(len(ids)); tune, test = perm[:len(ids) // 2], perm[len(ids) // 2:]
own = lambda idx, n: np.array([np.log1p(ser[ids[i]][:n].mean()) for i in idx])
def knn(idx, k): return np.array([np.median(tgt[tune[np.argsort(-S[i, tune])[:k]]]) for i in idx])
gm, rows = np.median(tgt[tune]), []
for n in OBS_LIST:
    best = None                                                      # tune k and weight on the tuning half only
    for k in K_LIST:
        kt = knn(tune, k)
        for a in (A_LIST if n else [0.0]):
            e = np.abs((a * own(tune, n) if n else 0) + (1 - a) * kt - tgt[tune]).mean()
            if best is None or e < best[0]: best = (e, k, a)
    _, k, a = best
    ow = own(test, n) if n else np.full(len(test), gm); kt = knn(test, k)
    P = {"Global median": np.full(len(test), gm), "Own early sales": ow, "Text-similar items": kt, "Tuned blend": a * ow + (1 - a) * kt}
    err = {m: np.abs(v - tgt[test]) for m, v in P.items()}
    base = min(["Global median", "Own early sales"], key=lambda m: err[m].mean())
    d = err[base] - err["Tuned blend"]; bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append([n, *[round(err[m].mean(), 3) for m in P], f"k={k}, w_own={a:.1f}", base, round(d.mean(), 3), f"{lo:.3f} to {hi:.3f}",
                 "WINS" if lo > 0 else "no clear win"])
out = pd.DataFrame(rows, columns=["Days of history", *P, "Learned settings", "Best simple baseline", "Improvement", "95% range", "Verdict"])
print(f"\nTuned on {len(tune)} products, tested once on {len(test)} unseen products (log-scale error, lower is better):\n")
print(out.to_string(index=False)); out.to_csv("benchmark_v2_results.csv", index=False)
print("\nSaved benchmark_v2_results.csv. 'WINS' needs the whole 95% range above zero.")
