import os
import time
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from datetime import datetime, timedelta
from dateutil import tz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
import logging

# === ✅ Logging ===
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# === ✅ API Keys ===
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY") or "PK0RACKZT99K12C01NVX"
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY") or "C9SebfboAEHVOl6eELVNei0qU8ia7uxxFxQMsAAk"

# === ✅ Parameters ===
SYMBOLS = ["SPY", "AAPL", "MSFT"]
POLL_INTERVAL = 60
SEQUENCE_LENGTH = 10  # for LSTM sequences
FEATURES = ["Open", "High", "Low", "Close", "Volume"]

# === ✅ Paths ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(base_dir, "models", "lstm_autoencoder.h5")
scaler_path = os.path.join(base_dir, "models", "scaler_lstm.pkl")
log_path = os.path.join(base_dir, "logs", "live_anomalies_lstm.csv")

# === ✅ Load LSTM Model & Scaler ===
logger.info("🧠 Loading LSTM model and scaler...")
model = tf.keras.models.load_model(model_path, compile=False)
scaler = joblib.load(scaler_path)

# === ✅ Alpaca client ===
client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)


def is_market_open():
    now = datetime.now(tz=tz.gettz("America/New_York"))
    if now.weekday() >= 5:
        return False
    return now.replace(hour=9, minute=30) <= now <= now.replace(hour=16, minute=0)


def get_sample_data():
    now = datetime.now(tz=tz.gettz("America/New_York"))
    timestamps = [now - timedelta(minutes=i) for i in range(SEQUENCE_LENGTH)]
    return pd.DataFrame({
        "timestamp": timestamps[::-1],
        "symbol": ["AAPL"] * SEQUENCE_LENGTH,
        "Open": np.random.uniform(100, 120, SEQUENCE_LENGTH),
        "High": np.random.uniform(120, 130, SEQUENCE_LENGTH),
        "Low": np.random.uniform(95, 115, SEQUENCE_LENGTH),
        "Close": np.random.uniform(100, 125, SEQUENCE_LENGTH),
        "Volume": np.random.randint(1000000, 1500000, SEQUENCE_LENGTH)
    })


def fetch_data(symbol):
    now = datetime.now(tz=tz.gettz("America/New_York"))
    start = now - timedelta(minutes=SEQUENCE_LENGTH + 5)

    try:
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=start,
            end=now,
            feed="iex"
        )
        df = client.get_stock_bars(request).df
        df = df[df.index.get_level_values("symbol") == symbol].reset_index()
        df.rename(columns={
            "timestamp": "timestamp",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume"
        }, inplace=True)
        return df.tail(SEQUENCE_LENGTH)
    except Exception as e:
        logger.warning(f"⚠️ Fallback triggered for {symbol}: {e}")
        return get_sample_data()


def detect_anomaly(df):
    try:
        X = scaler.transform(df[FEATURES])
        X_seq = np.expand_dims(X, axis=0)  # shape: (1, SEQ_LEN, features)
        reconstruction = model.predict(X_seq, verbose=0)
        mse = np.mean((X_seq - reconstruction) ** 2)
        threshold = 0.1  # 🔧 can be tuned or dynamic
        return mse > threshold, mse
    except Exception as e:
        logger.error(f"❌ Detection failed: {e}")
        return False, 0.0



def handle_fallback(symbol, model_path, scaler_path, log_file):
    """
    Simulates fallback anomaly handling by generating dummy data.
    """
    import pandas as pd
    import numpy as np
    from datetime import datetime

    timestamp = datetime.now().isoformat()
    open_price = np.random.uniform(400, 420)
    high = open_price + np.random.uniform(0, 5)
    low = open_price - np.random.uniform(0, 5)
    close = np.random.uniform(low, high)
    volume = int(np.random.uniform(1e5, 5e6))
    is_anomaly = True
    mse = float(np.random.uniform(0.01, 1.0) * 1e11)

    row = [timestamp, symbol, open_price, high, low, close, volume, is_anomaly, mse]

    df = pd.DataFrame([row], columns=[
        "timestamp", "symbol", "Open", "High", "Low", "Close", "Volume", "is_anomaly", "mse"
    ])

    df.to_csv(log_file, mode="a", header=not os.path.exists(log_file), index=False)
    return df


def main():
    logger.info("🚀 LSTM Live Streaming Started")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("timestamp,symbol,Open,High,Low,Close,Volume,is_anomaly,mse\n")

    while True:
        for symbol in SYMBOLS:
            df = fetch_data(symbol)
            if df is None or len(df) < SEQUENCE_LENGTH:
                logger.warning(f"⏳ Insufficient data for {symbol}")
                continue

            is_anomaly, mse = detect_anomaly(df)
            df_latest = df.iloc[-1:]
            df_latest = df_latest.copy()
            df_latest.loc[:, "symbol"] = symbol
            df_latest.loc[:, "is_anomaly"] = is_anomaly
            df_latest.loc[:, "mse"] = mse

            df_latest.to_csv(log_path, mode="a", index=False, header=False)

            if is_anomaly:
                logger.warning(f"🚨 Anomaly Detected: {symbol} | MSE: {mse:.6f}")
            else:
                logger.info(f"✅ {symbol} OK | MSE: {mse:.6f}")

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
