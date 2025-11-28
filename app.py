import os
import json
from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template, abort
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import models
import database

# Simple secret for retrain endpoint (set in Render as env var if you want)
MANUAL_RETRAIN_TOKEN = os.getenv("MANUAL_RETRAIN_TOKEN", "changeme")

app = Flask(__name__)
db = database.Database("signals.db")
analyzer = SentimentIntensityAnalyzer()

# Home / dashboard
@app.route("/")
def home():
    latest = db.get_latest_signals(limit=50)
    stats = db.get_stats()
    return render_template("dashboard.html", signals=latest, stats=stats)

# Raw latest signal JSON
@app.route("/signal", methods=["GET"])
def get_latest_signal():
    row = db.get_latest_signals(limit=1)
    if not row:
        return jsonify({"status":"no-signals"}), 404
    signal = row[0]
    # Run AI filter to produce final decision + confidence
    final = models.process_signal_with_ai(signal, analyzer)
    return jsonify(final)

# Receive TradingView webhook
@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({"error":"invalid json"}), 400

    # Minimal required fields: ticker, signal, price, time optional
    ticker = payload.get("ticker") or payload.get("symbol") or payload.get("s")
    raw_signal = payload.get("signal") or payload.get("action")
    price = payload.get("price")
    timestamp = payload.get("time") or datetime.now(timezone.utc).isoformat()

    if not ticker or not raw_signal or price is None:
        # store raw in DB for diagnosis
        db.insert_raw(payload)
        return jsonify({"error":"missing fields", "payload": payload}), 400

    record = {
        "ticker": str(ticker),
        "raw_signal": str(raw_signal).upper(),
        "price": float(price),
        "time": timestamp,
        "payload": json.dumps(payload)
    }
    db.insert_signal(record)
    return jsonify({"status":"ok"}), 200

# Manual retrain endpoint (protected by token)
@app.route("/retrain", methods=["POST"])
def retrain():
    token = request.args.get("token", "")
    if token != MANUAL_RETRAIN_TOKEN:
        abort(403)
    result = models.retrain_models(db)
    return jsonify({"retrained": result}), 200

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
