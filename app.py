from flask import Flask, jsonify, render_template
from forecast import load, analyse
app = Flask(__name__); cache = {}
def data():
    if not cache:
        p, s = load(); rows, bench, gain = analyse(p, s)
        cache.update(rows=rows, bench=bench, gain=gain, s=s)
    return cache
@app.route("/")
def home(): return render_template("index.html")
@app.route("/api/summary")
def summary():
    d = data(); return jsonify(rows=d["rows"], bench=d["bench"], gain=d["gain"])
@app.route("/api/history/<int:i>")
def history(i):
    s = data()["s"]; g = s[s.product_id == i].sort_values("sale_date").tail(60)
    rate = next((r["rate"] for r in data()["rows"] if r["id"] == i), 0)
    return jsonify(dates=g.sale_date.dt.strftime("%d %b").tolist(), qty=g.qty.tolist(), rate=rate)
@app.route("/api/refresh", methods=["POST"])
def refresh(): cache.clear(); return jsonify(ok=True)
if __name__ == "__main__": app.run(debug=False)
