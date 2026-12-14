"""Loads a REAL retail transaction file into the project's tables.
Dataset: UCI 'Online Retail II' (CC BY 4.0). Download from
https://archive.ics.uci.edu/dataset/502/online+retail+ii  and put the file in the 'data' folder.
Works with .xlsx (needs: pip install openpyxl) or .csv (save each sheet from Excel as CSV)."""
import glob, sys, pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from db import conn, init

files = sorted(glob.glob("data/*.csv") + glob.glob("data/*.xlsx"))
if not files: sys.exit("No dataset found. Put the downloaded file inside the 'data' folder.")
parts = []
for f in files:
    if f.endswith(".csv"): parts.append(pd.read_csv(f, encoding="latin-1"))
    else:
        try: parts += list(pd.read_excel(f, sheet_name=None).values())
        except ImportError: sys.exit("Reading .xlsx needs openpyxl (pip install openpyxl), or save the file as CSV from Excel.")
df = pd.concat(parts, ignore_index=True).rename(columns={"InvoiceNo": "Invoice", "UnitPrice": "Price"})
df = df.dropna(subset=["Description", "StockCode"])
df["Invoice"], df["StockCode"] = df["Invoice"].astype(str), df["StockCode"].astype(str)
df = df[~df.Invoice.str.startswith("C") & (df.Quantity > 0) & (df.Price > 0) & df.StockCode.str.match(r"^\d{5}")]
df["day"] = pd.to_datetime(df.InvoiceDate, errors="coerce").dt.normalize()
df = df.dropna(subset=["day"])
print("Date range found:", df.day.min().date(), "to", df.day.max().date(), "(UCI file should be 2009-12-01 to 2011-12-09)")

d = df.groupby(["StockCode", "day"]).Quantity.sum().reset_index()
end = d.day.max()
g = d.groupby("StockCode").day.agg(["max", "count"])
active = g[(g["count"] >= 60) & (g["max"] >= end - pd.Timedelta(days=60))].index   # sells often and is still on sale
top = d[d.StockCode.isin(active)].groupby("StockCode").Quantity.sum().nlargest(400).index
info = df[df.StockCode.isin(top)].groupby("StockCode").agg(desc=("Description", lambda x: x.mode().iat[0]), price=("Price", "median")).loc[top]

tf = TfidfVectorizer(stop_words="english", min_df=2); X = tf.fit_transform(info.desc)   # product groups from names
km = KMeans(8, n_init=10, random_state=0).fit(X); terms = tf.get_feature_names_out()
label = {c: terms[km.cluster_centers_[c].argmax()].title() + " group" for c in range(8)}
groups = dict(tuple(d[d.StockCode.isin(top)].groupby("StockCode")))
P, S = [], []
for n, code in enumerate(top, 1):
    x = groups[code].set_index("day").Quantity
    x = x.reindex(pd.date_range(x.index.min(), end), fill_value=0)
    P.append((n, info.desc[code].title()[:70], label[km.labels_[n - 1]], round(float(info.price[code]), 2),
              str(x.index[0].date()), int(round(14 * x[-28:].mean())), 7))   # stock and lead time are placeholders
    S.append(pd.DataFrame({"product_id": n, "sale_date": x.index.strftime("%Y-%m-%d"), "qty": x.values.astype(int)}))
init()
with conn() as c:
    c.execute("DELETE FROM sales"); c.execute("DELETE FROM products")
    pd.DataFrame(P, columns=["id", "name", "category", "price", "launch_date", "stock", "lead_time"]).to_sql("products", c, if_exists="append", index=False)
    pd.concat(S).to_sql("sales", c, if_exists="append", index=False)
print(f"Loaded {len(P)} real products. NOTE: stock (14 days of sales) and lead time (7 days) are placeholders - the file has no stock data.")
