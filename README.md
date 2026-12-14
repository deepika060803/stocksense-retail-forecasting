# StockSense – Demand Forecasting and Reorder Planning for Small Retailers

A free, runs-on-a-laptop tool that forecasts product demand, classifies how each product sells,
recommends reorder quantities, and honestly tests how well new products (no sales history) can be forecast.

Built with Python, SQLite, scikit-learn, Flask and Chart.js.

## What it does
- **Demand classification:** labels each product smooth, erratic, intermittent or lumpy (Syntetos-Boylan method).
- **Model selection per product:** compares Naive-7, Moving average, Croston-SBA and Gradient boosting; picks the best on one window and verifies it on the next.
- **New-product (cold-start) forecasting:** blends a product's own first days with sales of similar items.
- **Reorder planning:** reorder point, safety stock and suggested order quantity from the forecast and its variability.
- **Dashboard:** KPIs, model comparison by demand type, searchable reorder table, per-product sales chart.
- **Benchmarks on real data** (see below).

## Findings (real data)
Dataset: UCI *Online Retail II* (UK online gift-ware retailer, 2009-12-01 to 2011-12-09).
Test: 136 real product launches. Each product is treated as new and shown only its first 14 days;
methods predict its average daily sales on days 15-44. Lower is better.

| Method | Error (units/day) | Error (log scale) |
|---|---|---|
| Own first 14 days | 59.7 | 0.589 |
| Global average | 28.6 | 0.872 |
| Blend (similar items + own) | 78.9 | 0.876 |
| Category average | 30.8 | 0.901 |
| Similar items (k=3, by price) | 86.3 | 0.938 |

**Result:** the first similarity method (matching by price and name-based groups) did **not** beat simple baselines.

### Stricter test (`benchmark_v2.py`)
Products are split into a tuning half and a test half; the method matches by product-name text and its
settings are learned on the tuning half only. A "win" requires the 95% range of the improvement to be above zero.

> TODO: run `python benchmark_v2.py` and paste the resulting table here, whatever it shows.

## Limitations
- One dataset from one UK wholesale-style retailer; results may not transfer to other shops or countries.
- Small test sets, so confidence ranges are wide.
- The dataset has no stock or lead-time data. `real_data.py` uses placeholders (stock = 14 days of sales, lead time = 7 days), so reorder alerts on it are illustrative only.
- No unit tests yet.

## Run it
```
pip install -r requirements.txt
python generate_data.py        # demo data, or see below for real data
python app.py                  # open http://127.0.0.1:5000
```
Real data: download *Online Retail II* from https://archive.ics.uci.edu/dataset/502/online+retail+ii
(licence CC BY 4.0), put the file in the `data` folder (the dataset is not included in this repo), then:
```
pip install openpyxl           # only for .xlsx files
python real_data.py
python benchmark.py
python benchmark_v2.py
```

## Project files
`db.py` database layer · `generate_data.py` demo data · `real_data.py` real-data loader ·
`forecast.py` models, classification, cold start, reorder logic · `app.py` Flask server ·
`templates/index.html` dashboard · `benchmark.py`, `benchmark_v2.py` evaluations.

## Data credit
UCI Machine Learning Repository, *Online Retail II* dataset, CC BY 4.0.
