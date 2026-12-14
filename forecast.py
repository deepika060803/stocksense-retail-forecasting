"""Demand classification, model selection per product, cold-start and reorder logic."""
import math, numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from db import conn
H, Z = 28, 1.65            # forecast horizon (days) and z-score for ~95% service level

def classify(y):           # Syntetos-Boylan demand classification
    nz = np.flatnonzero(y)
    if len(nz) < 2: return "lumpy"
    adi, q = len(y) / len(nz), y[nz]
    cv2 = (q.std() / q.mean()) ** 2
    if adi < 1.32: return "smooth" if cv2 < .49 else "erratic"
    return "intermittent" if cv2 < .49 else "lumpy"

def croston(y, a=.1):      # Croston with Syntetos-Boylan bias correction
    nz = np.flatnonzero(y)
    if len(nz) == 0: return 0.0
    z, p, q = y[nz[0]], nz[0] + 1.0, 1
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0: z += a * (y[t] - z); p += a * (q - p); q = 1
        else: q += 1
    return (1 - a / 2) * z / p

def _f(y, t): return [y[max(0, t-7):t].mean(), y[max(0, t-28):t].mean(), y[t-1], y[max(0, t-90):t].mean()]
def gbm(y):
    if len(y) < 120: return None
    ts = range(30, len(y) - 7)
    m = GradientBoostingRegressor(n_estimators=80, max_depth=3, random_state=0)
    m.fit([_f(y, t) for t in ts], [y[t:t+7].mean() for t in ts])
    return max(0.0, float(m.predict([_f(y, len(y))])[0]))

MODELS = {"Naive-7": lambda a: a[-7:].mean(), "Moving avg-28": lambda a: a[-28:].mean(),
          "Croston-SBA": croston, "Gradient boosting": gbm}

def score(train, test):    # RMSE of each model's daily rate against actual days
    out = {}
    for k, f in MODELS.items():
        v = f(train)
        if v is not None: out[k] = float(np.sqrt(np.mean((test - v) ** 2)))
    return out

def load():
    with conn() as c:
        p = pd.read_sql("SELECT * FROM products", c)
        s = pd.read_sql("SELECT * FROM sales", c, parse_dates=["sale_date"])
    return p, s

def analyse(p, s):
    ser = {i: g.sort_values("sale_date").qty.to_numpy(float) for i, g in s.groupby("product_id")}
    cat, price = dict(zip(p.id, p.category)), dict(zip(p.id, p.price))
    mature = [i for i, y in ser.items() if len(y) >= 180]
    rows, err, gains = [], {}, []
    for r in p.itertuples():
        y = ser.get(r.id, np.zeros(0)); n = len(y)
        if n < 90:         # cold start: borrow the early sales of similar mature products
            sim = sorted((m for m in mature if cat[m] == r.category), key=lambda m: abs(price[m] - r.price))[:3]
            sr = float(np.mean([ser[m][:30].mean() for m in sim])) if sim else 0.0
            w = n / 90; rate = w * (y.mean() if n else 0) + (1 - w) * sr
            cls, model, sd = "new", "Similar-item blend", max(math.sqrt(rate), .5)
        else:              # pick the model on an older window, then verify it on the latest window
            cls = classify(y)
            model = min(sc := score(y[:-2*H], y[-2*H:-H]), key=sc.get)
            ev = score(y[:-H], y[-H:])
            if model in ev:
                err.setdefault(cls, {}).setdefault(model, []).append(ev[model])
                for k, v in ev.items():
                    if k != model: err[cls].setdefault(k, []).append(v)
                if ev["Naive-7"] > 0: gains.append(ev[model] / ev["Naive-7"])
            rate, sd = MODELS[model](y), float(np.std(y[-56:]))
        ss = Z * sd * math.sqrt(r.lead_time); rop = rate * r.lead_time + ss
        need = max(0, math.ceil(rate * (r.lead_time + 7) + ss - r.stock))
        status = "Reorder now" if r.stock <= rop else "Running low" if r.stock <= rop * 1.3 else "Healthy"
        rows.append(dict(id=int(r.id), name=r.name, category=r.category, demand=cls, model=model,
                         stock=int(r.stock), forecast=round(rate * H), reorder_point=round(rop),
                         order_qty=int(need), status=status, rate=round(rate, 2)))
    bench = {c: {k: round(float(np.mean(v)), 2) for k, v in m.items()} for c, m in err.items()}
    gain = round(100 * (1 - float(np.mean(gains))), 1) if gains else 0
    return rows, bench, gain
