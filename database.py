import sqlite3
import json
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_payloads (
    id INTEGER PRIMARY KEY,
    received_at TEXT,
    payload TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY,
    ticker TEXT,
    raw_signal TEXT,
    price REAL,
    time TEXT,
    payload TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS outcomes (
    id INTEGER PRIMARY KEY,
    signal_id INTEGER,
    forward_return REAL,
    label INTEGER,
    computed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

class Database:
    def __init__(self, path="signals.db"):
        self.path = path
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def insert_raw(self, payload):
        cur = self.conn.cursor()
        cur.execute("INSERT INTO raw_payloads(received_at, payload) VALUES(?,?)",
                    (datetime.utcnow().isoformat(), json.dumps(payload)))
        self.conn.commit()

    def insert_signal(self, record):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO signals(ticker, raw_signal, price, time, payload) VALUES(?,?,?,?,?)",
            (record["ticker"], record["raw_signal"], record["price"], record["time"], record["payload"])
        )
        self.conn.commit()
        return cur.lastrowid

    def get_latest_signals(self, limit=20):
        cur = self.conn.cursor()
        cur.execute("SELECT id, ticker, raw_signal, price, time, payload, created_at FROM signals ORDER BY id DESC LIMIT ?", (limit,))
        rows = cur.fetchall()
        results = []
        for r in rows:
            results.append({
                "id": r[0],
                "ticker": r[1],
                "raw_signal": r[2],
                "price": r[3],
                "time": r[4],
                "payload": json.loads(r[5]) if r[5] else None,
                "created_at": r[6]
            })
        return results

    def get_all_signals(self):
        cur = self.conn.cursor()
        cur.execute("SELECT id, ticker, raw_signal, price, time FROM signals ORDER BY id ASC")
        return cur.fetchall()

    def insert_outcome(self, signal_id, forward_return, label):
        cur = self.conn.cursor()
        cur.execute("INSERT INTO outcomes(signal_id, forward_return, label) VALUES(?,?,?)",
                    (signal_id, forward_return, label))
        self.conn.commit()

    def get_stats(self):
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM signals")
        total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM outcomes")
        outcomes = cur.fetchone()[0]
        return {"total_signals": total, "computed_outcomes": outcomes}
