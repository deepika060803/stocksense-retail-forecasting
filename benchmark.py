"""Honest test of the new-product (cold-start) method on real data.
Each product that launched inside the data is treated as new: we show the methods only its first
14 days, then compare their prediction with what it actually sold on days 15-44."""
import numpy as np, pandas as pd
from forecast import load
OBS, TGT, K = 14, 30, 3
p, s = load()
ser = {i: g.sort_values("sale_date").qty.to_numpy(float) for i, g in s.groupby("product_id")}
start = pd.to_datetime(s.sale_date).min()
launch = dict(zip(p.id, pd.to_datetime(p.launch_date)))
pool = [i for i, y in ser.items() if len(y) >= OBS + TGT and launch[i] > start + pd.Timedelta(days=30)]
if len(pool) < 20:
    print("Few true launches in this data - using all products with enough history instead.")
    pool = [i for i, y in ser.items() if len(y) >= OBS + TGT]
cat, price = dict(zip(p.id, p.category)), dict(zip(p.id, p.price))
early = {i: ser[i][:30].mean() for i in pool}
res = {m: [] for m in ["Own first 14 days", "Global average", "Category average", "Similar items (k=3)", "Blend (StockSense)"]}
act = []
for i in pool:
    y = ser[i]; others = [j for j in pool if j != i]; own = y[:OBS].mean(); act.append(y[OBS:OBS + TGT].mean())
    same = [j for j in others if cat[j] == cat[i]] or others
    sim = sorted(same, key=lambda j: abs(price[j] - price[i]))[:K]
    simr = np.mean([early[j] for j in sim]); w = OBS / 90
    for m, v in zip(res, [own, np.mean([early[j] for j in others]), np.mean([early[j] for j in same]), simr, w * own + (1 - w) * simr]):
        res[m].append(v)
act = np.array(act); rows = []
for m, v in res.items():
    v = np.array(v); rows.append((m, round(np.abs(v - act).mean(), 3), round(np.abs(np.log1p(v) - np.log1p(act)).mean(), 3)))
out = pd.DataFrame(rows, columns=["Method", "Avg error (units/day)", "Avg error (log scale)"]).sort_values("Avg error (log scale)")
print(f"\nCold-start test on {len(pool)} products (lower is better):\n"); print(out.to_string(index=False))
out.to_csv("benchmark_results.csv", index=False); print("\nSaved benchmark_results.csv")
