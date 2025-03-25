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
import logging

# === ✅ Configure logging ===
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# === ✅ Alpaca API Credentials ===
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY") or "PK0RACKZT99K12C01NVX"
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY") or "C9SebfboAEHVOl6eELVNei0qU8ia7uxxFxQMsAAk"

# === ✅ Symbol and polling interval ===
SYMBOLS = ["SPY", "AAPL", "MSFT", "AMZN"]  # Multiple symbols for better demo
POLL_INTERVAL = 60  # seconds
LOOKBACK_MINUTES = 60  # Look back further for data

# === ✅ Features used for anomaly detection ===
FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# === ✅ Setup paths ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(base_dir, "models", "autoencoder.h5")
scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
log_path = os.path.join(base_dir, "logs", "live_anomalies.csv")


# === ✅ Fallback to sample data if market is closed ===
def get_sample_data():
    """Generate sample data when market is closed for demonstration"""
    logger.info("📊 Generating sample data for demonstration")
    base = datetime.now(tz=tz.gettz("America/New_York"))

    sample = pd.DataFrame({
        'timestamp': [base - timedelta(minutes=i) for i in range(5)],
        'symbol': ['SPY'] * 5,
        'Open': [410.2, 410.5, 410.7, 411.0, 411.2],
        'High': [410.8, 410.9, 411.0, 411.3, 411.5],
        'Low': [409.9, 410.1, 410.3, 410.7, 410.9],
        'Close': [410.5, 410.7, 411.0, 411.2, 411.0],
        'Volume': [1200000, 980000, 1050000, 1120000, 1300000]
    })
    return sample


# === ✅ Check if market is open ===
def is_market_open():
    """Check if the US market is currently open"""
    now = datetime.now(tz=tz.gettz("America/New_York"))
    # Market hours: 9:30 AM - 4:00 PM Eastern, Monday-Friday
    if now.weekday() >= 5:  # Saturday or Sunday
        return False
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return market_open <= now <= market_close


try:
    # === ✅ Load trained model and scaler ===
    logger.info("🧠 Loading model and scaler")
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    # === ✅ Alpaca Client (IEX feed for free-tier accounts) ===
    client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    logger.info("🔑 Alpaca client initialized")

except Exception as e:
    logger.error(f"❌ Startup error: {e}")
    raise


def fetch_latest_bars():
    """
    Fetch the latest 1-minute bars for multiple symbols.
    Returns data even if market is closed (for demonstration purposes).
    """
    if not is_market_open():
        logger.info("📈 Market is currently closed, using sample data")
        return get_sample_data()

    now = datetime.now(tz=tz.gettz("America/New_York"))
    start = now - timedelta(minutes=LOOKBACK_MINUTES)

    try:
        request = StockBarsRequest(
            symbol_or_symbols=SYMBOLS,
            timeframe=TimeFrame.Minute,
            start=start,
            end=now,
            feed="iex"  # ✅ IEX feed (allowed in free tier)
        )

        bars_df = client.get_stock_bars(request).df

        if bars_df.empty:
            logger.warning("⚠️ No data received from Alpaca")
            return get_sample_data()

        logger.info(f"✅ Fetched {len(bars_df)} bars for {', '.join(SYMBOLS)}")

        # Process and prepare the dataframe
        bars_df.reset_index(inplace=True)

        # Rename columns to match expected format
        bars_df.rename(columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume"
        }, inplace=True)

        return bars_df

    except Exception as e:
        logger.error(f"❌ Error fetching data: {e}")
        # Fall back to sample data on error
        return get_sample_data()


def detect_anomaly(data_df):
    """
    Detect if the given data contains anomalies using the trained autoencoder.
    """
    try:
        X = scaler.transform(data_df[FEATURE_COLUMNS])
        reconstruction = model.predict(X, verbose=0)  # Suppress prediction messages
        mse = np.mean((X - reconstruction) ** 2, axis=1)
        threshold = np.percentile(mse, 95)
        is_anomaly = mse > threshold
        return is_anomaly, mse
    except Exception as e:
        logger.error(f"❌ Anomaly detection error: {e}")
        return np.zeros(len(data_df), dtype=bool), np.zeros(len(data_df))

# At the bottom of stream_data.py and stream_data_lstm.py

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
    logger.info("🚀 Alpaca Streaming Started")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Write headers if log doesn't exist
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("timestamp,symbol,Open,High,Low,Close,Volume,is_anomaly,mse\n")

    # Main loop
    while True:
        try:
            df = fetch_latest_bars()
            if df is not None and not df.empty:
                is_anomaly, mse = detect_anomaly(df[FEATURE_COLUMNS])
                df["is_anomaly"] = is_anomaly
                df["mse"] = mse

                # Save results to log
                df.to_csv(log_path, mode="a", index=False, header=False)

                # Report anomalies
                anomalies = df[df["is_anomaly"]]
                if not anomalies.empty:
                    for _, row in anomalies.iterrows():
                        logger.info(
                            f"⚠️ ANOMALY DETECTED: {row['symbol']} at {row['timestamp']} | MSE: {row['mse']:.6f}")
                else:
                    logger.info(f"✅ Processed {len(df)} bars. No anomalies detected.")
            else:
                logger.info("⏳ No data available, waiting...")

        except Exception as e:
            logger.error(f"❌ Runtime error: {e}")

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()