"""Creates one year of demo shop data. Replace with your own sales via the same two tables."""
import numpy as np, pandas as pd
from db import conn, init
rng = np.random.default_rng(7); init()
with conn() as c:
    c.execute("DELETE FROM sales"); c.execute("DELETE FROM products")
days = pd.date_range(end=pd.Timestamp.today().normalize(), periods=365)
cats = ["Grocery", "Beverages", "Stationery", "Personal Care"]
P, S = [], []
for i in range(1, 46):
    cat, kind = cats[i % 4], ["smooth", "inter", "lumpy"][i % 3]
    new = i > 40
    launch = days[-int(rng.integers(10, 28))] if new else days[0]
    base = {"smooth": rng.uniform(8, 25), "inter": rng.uniform(.2, .9), "lumpy": rng.uniform(.15, .5)}[kind]
    P.append((i, f"{cat} item {i:02d}", cat, round(float(rng.uniform(20, 400)), 2),
              str(launch.date()), int(rng.integers(20, 120)), int(rng.integers(2, 7))))
    for d in days[days >= launch]:
        lam = base * (1.25 if d.dayofweek >= 5 else 1)
        q = rng.poisson(lam) if kind != "lumpy" else (rng.poisson(lam) * int(rng.integers(3, 12)) if rng.random() < .5 else 0)
        S.append((i, str(d.date()), int(q)))
with conn() as c:
    pd.DataFrame(P, columns=["id","name","category","price","launch_date","stock","lead_time"]).to_sql("products", c, if_exists="append", index=False)
    pd.DataFrame(S, columns=["product_id","sale_date","qty"]).to_sql("sales", c, if_exists="append", index=False)
print("Loaded", len(P), "products and", len(S), "sales rows")
