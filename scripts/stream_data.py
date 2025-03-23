import os
import time
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
from dateutil import tz

# ✅ Alpaca credentials (replace with os.environ or secrets for production)
ALPACA_API_KEY = os.getenv("PK0RACKZT99K12C01NVX") or "PK0RACKZT99K12C01NVX"
ALPACA_SECRET_KEY = os.getenv("C9SebfboAEHVOl6eELVNei0qU8ia7uxxFxQMsAAk") or "C9SebfboAEHVOl6eELVNei0qU8ia7uxxFxQMsAAk"

# ✅ Target symbol
SYMBOL = "AAPL"
POLL_INTERVAL = 60  # seconds

# ✅ Features used during model training
FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# ✅ Load model and scaler
model = tf.keras.models.load_model("models/autoencoder.h5")
scaler = joblib.load("models/scaler.pkl")

# ✅ Setup Alpaca client
client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)


def fetch_latest_bar(symbol):
    """
    Fetch latest 1-minute bar from Alpaca.
    """
    now = datetime.now(tz=tz.gettz("America/New_York"))
    start = now - timedelta(minutes=2)

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=start,
        end=now
    )

    df = client.get_stock_bars(request).df
    if df.empty:
        print("⚠️ No data received from Alpaca.")
        return None

    latest = df[df.index.get_level_values("symbol") == symbol].tail(1)
    latest.reset_index(inplace=True)

    latest.rename(columns={
        "timestamp": "timestamp",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"
    }, inplace=True)

    return latest[["timestamp"] + FEATURE_COLUMNS]


def detect_anomaly(data_df):
    """
    Detect if the given row is an anomaly.
    """
    X = scaler.transform(data_df[FEATURE_COLUMNS])
    reconstruction = model.predict(X)
    mse = np.mean((X - reconstruction) ** 2, axis=1)
    threshold = np.percentile(mse, 95)
    return mse[0] > threshold, mse[0]


def main():
    print("🚀 Alpaca Streaming Started")
    os.makedirs("logs", exist_ok=True)
    log_file = "logs/live_anomalies.csv"

    if not os.path.exists(log_file):
        with open(log_file, "w") as f:
            f.write("timestamp,Open,High,Low,Close,Volume,is_anomaly,mse\n")

    while True:
        try:
            df = fetch_latest_bar(SYMBOL)
            if df is not None:
                is_anomaly, mse = detect_anomaly(df)
                df["is_anomaly"] = is_anomaly
                df["mse"] = mse
                df.to_csv(log_file, mode="a", index=False, header=False)
                print(f"{df['timestamp'].values[0]} | Anomaly: {is_anomaly} | MSE: {mse:.6f}")
            else:
                print("⏳ Waiting for new bar...")
        except Exception as e:
            print(f"❌ Error: {e}")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
