"""Database layer using Python's built-in sqlite3 (nothing extra to install)."""
import sqlite3
DB = "retail.db"
def conn(): return sqlite3.connect(DB)
def init():
    with conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT,
        category TEXT, price REAL, launch_date TEXT, stock INTEGER, lead_time INTEGER)""")
        c.execute("""CREATE TABLE IF NOT EXISTS sales(product_id INTEGER, sale_date TEXT, qty INTEGER,
        PRIMARY KEY(product_id, sale_date))""")
