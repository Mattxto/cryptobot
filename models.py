import json
import time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

# --- AI-enhanced processing for a single incoming signal ---
def process_signal_with_ai(signal_row, vader_analyzer: SentimentIntensityAnalyzer):
    # signal_row: dict from DB
    raw = signal_row
    text_for_sentiment = ""
    if raw.get("payload"):
        try:
            text_for_sentiment = json.dumps(raw["payload"])
        except:
            text_for_sentiment = str(raw["payload"])
    vs = vader_analyzer.polarity_scores(text_for_sentiment)
    # basic numeric scoring:
    base_conf = 0.5
    # raw signal boost
    if raw["raw_signal"] == "BUY":
        base_conf += 0.15
    elif raw["raw_signal"] == "SELL":
        base_conf -= 0.15
    # sentiment adjustment
    base_conf += (vs["compound"] * 0.3)  # tuneable
    # clamp 0..1
    confidence = max(0.0, min(1.0, base_conf))
    final = {
        "id": raw["id"],
        "ticker": raw["ticker"],
        "raw_signal": raw["raw_signal"],
        "price": raw["price"],
        "time": raw["time"],
        "vader": vs,
        "confidence": round(confidence, 3),
        "final_signal": decide_from_confidence(raw["raw_signal"], confidence)
    }
    return final

def decide_from_confidence(raw_signal, confidence, buy_th=0.6, sell_th=0.4):
    if raw_signal == "BUY":
        return "BUY" if confidence >= buy_th else "HOLD"
    if raw_signal == "SELL":
        return "SELL" if confidence <= sell_th else "HOLD"
    return "HOLD"

# --- ADAPTIVE: simple retrain that computes forward return labels and fits a tiny classifier ---
def retrain_models(db):
    # 1) fetch historical signals
    rows = db.get_all_signals()  # id, ticker, raw_signal, price, time
    if not rows or len(rows) < 20:
        return {"ok": False, "reason": "not enough data"}

    df = pd.DataFrame(rows, columns=["id", "ticker", "raw_signal", "price", "time"])
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    # compute forward 1-day return using yfinance (best-effort)
    labels = []
    forward_returns = []
    for idx, row in df.iterrows():
        t = row["ticker"]
        ts = row["time"]
        try:
            # fetch next-day close relative to our price
            start = (ts + pd.Timedelta(days=0)).strftime("%Y-%m-%d")
            end = (ts + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            hist = yf.download(t, start=start, end=end, progress=False)
            if hist.empty:
                forward_returns.append(np.nan)
                labels.append(np.nan)
                continue
            # choose next close after ts
            next_close = hist['Close'].iloc[-1]
            fr = (next_close / row["price"]) - 1.0
            forward_returns.append(fr)
            # label: 1 if next-day return > 0.2% else 0
            labels.append(1 if fr > 0.002 else 0)
        except Exception as e:
            forward_returns.append(np.nan)
            labels.append(np.nan)
        time.sleep(0.1)  # polite pause

    df["forward_return"] = forward_returns
    df["label"] = labels
    df = df.dropna().reset_index(drop=True)
    if df.empty or len(df) < 20:
        return {"ok": False, "reason": "not enough labelled data"}

    # build features: raw_signal (BUY=1 SELL= -1), price-return features (simple)
    df["signal_num"] = df["raw_signal"].map({"BUY":1, "SELL":-1}).fillna(0)
    df["ret_1"] = df["price"].pct_change().fillna(0)
    X = df[["signal_num", "ret_1"]].values
    y = df["label"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression()
    clf.fit(Xs, y)

    # Save model to disk (simple)
    import pickle
    model_bundle = {"clf": clf, "scaler": scaler}
    with open("adaptive_model.pkl", "wb") as f:
        pickle.dump(model_bundle, f)

    # store outcomes back to DB for monitoring
    for _, r in df.iterrows():
        try:
            db.insert_outcome(int(r["id"]), float(r["forward_return"]), int(r["label"]))
        except:
            pass

    return {"ok": True, "trained_on": len(df)}

# Optional helper to load model (if used later)
def load_model():
    import pickle, os
    if not os.path.exists("adaptive_model.pkl"):
        return None
    with open("adaptive_model.pkl","rb") as f:
        return pickle.load(f)
