"""
stream_data.py

Real-time anomaly detection pipeline for financial time-series data using an ensemble
of Dense and LSTM Autoencoders. Includes adaptive thresholding, risk scoring, SHAP-LIME
explanations, and model drift detection. Streams data from Alpaca or falls back to sample mode.
"""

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
import timeit
import json
from models.hybrid_explainer import generate_shap_lime_hybrid


# === Configure logging ===
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# === Alpaca API Credentials ===
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY") or "PK0RACKZT99K12C01NVX"
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY") or "C9SebfboAEHVOl6eELVNei0qU8ia7uxxFxQMsAAk"

# ===  Symbol and polling interval ===
SYMBOLS = ["SPY", "AAPL", "MSFT", "AMZN"]  # Multiple symbols for better demo
POLL_INTERVAL = 60  # seconds
LOOKBACK_MINUTES = 60  # Look back further for data

# === Features used for anomaly detection ===
FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# === Setup paths ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(base_dir, "models", "autoencoder.h5")
scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
log_path = os.path.join(base_dir, "logs", "live_anomalies.csv")


# === Fallback to sample data if market is closed ===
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


# ===  Check if market is open ===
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
    # ===  Load trained model and scaler ===
    logger.info("🧠 Loading model and scaler")
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    # ===  Alpaca Client (IEX feed for free-tier accounts) ===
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
            feed="iex"  #  IEX feed (allowed in free tier)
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


# === Load LSTM model and scaler globally ===
lstm_model_path = os.path.join(base_dir, "models", "lstm_autoencoder.h5")
lstm_scaler_path = os.path.join(base_dir, "models", "scaler_lstm.pkl")
model_lstm = tf.keras.models.load_model(lstm_model_path, compile=False)
scaler_lstm = joblib.load(lstm_scaler_path)

def detect_anomaly(data_df):
    """
        Detects anomalies using ensemble of Dense and LSTM autoencoders.
        Applies adaptive thresholding and returns anomaly flags, MSE, and risk scores.
        """
    try:
        # Load secondary model and scaler
        lstm_model_path = os.path.join(base_dir, "models", "lstm_autoencoder.h5")
        lstm_scaler_path = os.path.join(base_dir, "models", "scaler_lstm.pkl")
        model_lstm = tf.keras.models.load_model(lstm_model_path, compile=False)
        scaler_lstm = joblib.load(lstm_scaler_path)

        # Compute ensemble score
        input_data = data_df[FEATURE_COLUMNS].values
        mse = compute_ensemble_anomaly_score(input_data, scaler, model, scaler_lstm, model_lstm)

        # Convert to DataFrame to apply adaptive threshold
        mse_series = pd.Series(mse)
        threshold_series = compute_adaptive_threshold(mse_series)
        threshold_series = threshold_series.bfill()

        # Compare each MSE to its corresponding threshold
        is_anomaly = mse > threshold_series

        # Compute risk scores
        risk_scores = [compute_risk_score(m, t) for m, t in zip(mse, threshold_series)]

        return is_anomaly, mse, risk_scores

    except Exception as e:
        logger.error(f"❌ Ensemble anomaly detection error: {e}")
        return (
            np.zeros(len(data_df), dtype=bool),
            np.zeros(len(data_df)),
            np.zeros(len(data_df))
        )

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

def compute_ensemble_anomaly_score(input_data, scaler_dense, model_dense, scaler_lstm, model_lstm, timesteps=10):
    """
    Compute an ensemble anomaly score by combining Dense and LSTM Autoencoder outputs.
    """
    # ---- Preprocess for Dense ----
    # Scale input data and compute MSE from dense autoencoder
    scaled_dense = scaler_dense.transform(input_data)
    mse_dense = np.mean(np.square(model_dense.predict(scaled_dense, verbose=0) - scaled_dense), axis=1)

    # ---- Preprocess for LSTM ----
    # Expand input to 3D sequences and scale for LSTM model input
    # Reshape to 3D: (batch, timesteps, features)
    batch_size, n_features = input_data.shape
    seq_lstm = np.tile(input_data, (1, timesteps)).reshape(batch_size, timesteps, n_features)
    flat_seq = seq_lstm.reshape(-1, n_features)
    scaled_lstm_flat = scaler_lstm.transform(flat_seq)
    scaled_lstm = scaled_lstm_flat.reshape(batch_size, timesteps, n_features)
    mse_lstm = np.mean(np.square(model_lstm.predict(scaled_lstm, verbose=0) - scaled_lstm), axis=(1, 2))

    # ---- Combine Anomaly Scores ----
    # Use equal-weighted average of Dense and LSTM MSEs
    # Weighted average (can tune weights later)
    ensemble_score = 0.5 * mse_dense + 0.5 * mse_lstm
    return ensemble_score

def compute_adaptive_threshold(mse_series, window_size=50, multiplier=3):
    """
    Computes an adaptive threshold using rolling statistics.
    Rolling mean + 3*std = adaptive threshold that adjusts to market conditions
    """
    rolling_mean = mse_series.rolling(window=window_size).mean()
    rolling_std = mse_series.rolling(window=window_size).std()
    adaptive_threshold = rolling_mean + multiplier * rolling_std
    return adaptive_threshold


def compute_risk_score(mse, threshold):
    """
    Compute a risk score based on how much the MSE exceeds the threshold.
    Score is between 0 (not risky) and 1+ (very risky).
    """
    score = (mse - threshold) / threshold
    return max(score, 0.0)


def save_explanation_report(symbol, timestamp, input_vector, shap_lime_dict, mse, risk_score):
    """
    Save the explanation (SHAP+LIME) and metadata for a detected anomaly.
    """
    explanation = {
        "timestamp": str(timestamp),
        "symbol": symbol,
        "mse": float(mse),
        "risk_score": float(risk_score),
        "top_features": {}
    }

    for feature in input_vector.index:
        explanation["top_features"][feature] = {
            "value": float(input_vector[feature]),
            "shap": float(shap_lime_dict[feature]["shap"]),
            "lime": float(shap_lime_dict[feature]["lime"]),
            "combined": float(shap_lime_dict[feature]["combined"])
        }

    # Save to logs/explanations/{symbol}_{timestamp}.json
    explanation_dir = os.path.join(base_dir, "logs", "explanations")
    os.makedirs(explanation_dir, exist_ok=True)

    fname = f"{symbol}_{str(timestamp).replace(':', '-')}.json"
    fpath = os.path.join(explanation_dir, fname)

    with open(fpath, "w") as f:
        json.dump(explanation, f, indent=4)



def detect_model_drift(mse_series, window_size=100, drift_threshold=1.5):
    """
    Detects drift in anomaly scores by comparing the current mean to historical mean.

    Returns True if drift is detected.
    """
    if len(mse_series) < window_size * 2:
        return False  # Not enough data

    historical = mse_series[-2 * window_size:-window_size]
    recent = mse_series[-window_size:]

    mean_historical = np.mean(historical)
    mean_recent = np.mean(recent)

    if mean_historical == 0:
        return False

    drift_ratio = mean_recent / mean_historical
    logger.info(f"📈 Drift check: recent/historical MSE = {drift_ratio:.2f}")

    return drift_ratio > drift_threshold


def inject_synthetic_anomalies(df, injection_ratio=0.05, magnitude=3.0):
    """
    Injects synthetic anomalies into a DataFrame by modifying 'Close' or 'Volume'.
    Adds a new column 'is_injected_anomaly'.

    Args:
        df (pd.DataFrame): Stock data.
        injection_ratio (float): Proportion of rows to modify.
        magnitude (float): Scale of anomaly.

    Returns:
        pd.DataFrame: Modified DataFrame with anomalies and ground truth.
    """
    df = df.copy()
    df["is_injected_anomaly"] = 0
    n_inject = max(1, int(len(df) * injection_ratio))
    inject_indices = np.random.choice(df.index, size=n_inject, replace=False)

    for idx in inject_indices:
        col_to_modify = np.random.choice(["Close", "Volume"])
        original = df.at[idx, col_to_modify]
        df.at[idx, col_to_modify] = original * magnitude
        df.at[idx, "is_injected_anomaly"] = 1

    return df


def save_explanation_report(symbol, timestamp, input_vector, shap_lime_dict, mse, risk_score):
    import json
    explanation = {
        "timestamp": str(timestamp),
        "symbol": symbol,
        "mse": float(mse),
        "risk_score": float(risk_score),
        "top_features": {}
    }
    for feature in input_vector.index:
        explanation["top_features"][feature] = {
            "value": float(input_vector[feature]),
            "shap": float(shap_lime_dict[feature]["shap"]),
            "lime": float(shap_lime_dict[feature]["lime"]),
            "combined": float(shap_lime_dict[feature]["combined"])
        }

    explanation_dir = os.path.join(base_dir, "logs", "explanations")
    os.makedirs(explanation_dir, exist_ok=True)

    fname = f"{symbol}_{str(timestamp).replace(':', '-')}.json"
    with open(os.path.join(explanation_dir, fname), "w") as f:
        json.dump(explanation, f, indent=4)


# Periodically polls market data and processes each batch for anomalies
def main():
    """
        Main loop that streams market data, detects anomalies using ensemble models,
        generates SHAP-LIME explanations, logs anomalies, and monitors for model drift.
        """
    logger.info("🚀 Alpaca Streaming Started")
    total_processed = 0
    total_anomalies = 0
    total_latency = 0
    os.makedirs(os.path.dirname(log_path), exist_ok=True)


    # Write headers if log doesn't exist
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("timestamp,symbol,Open,High,Low,Close,Volume,is_anomaly,mse,risk_score\n")

    # Main loop
    while True:
        try:
            df = fetch_latest_bars()
            if df is not None and not df.empty:
                # Measure processing latency for throughput evaluation
                start_time = timeit.default_timer()
                # Ensemble anomaly detection with adaptive thresholding and risk scoring
                is_anomaly, mse, risk_scores = detect_anomaly(df[FEATURE_COLUMNS])
                df["is_anomaly"] = is_anomaly
                df["mse"] = mse
                df["risk_score"] = risk_scores

                elapsed = timeit.default_timer() - start_time
                total_latency += elapsed
                total_processed += len(df)
                total_anomalies += df["is_anomaly"].sum()

                # Optional: log throughput & latency every 5 loops
                if total_processed % (5 * len(SYMBOLS)) == 0:
                    avg_latency = total_latency / total_processed
                    anomaly_rate = total_anomalies / total_processed * 100
                    logger.info(
                        f"📊 Avg Latency: {avg_latency:.4f}s | Anomaly Rate: {anomaly_rate:.2f}% | Throughput: {total_processed} bars")

                # Export SHAP-LIME explanation to /logs/explanations for regulatory traceability
                df.to_csv(log_path, mode="a", index=False, header=False)

                # Report anomalies
                anomalies = df[df["is_anomaly"]]
                if not anomalies.empty:
                    for _, row in anomalies.iterrows():
                        logger.info(
                            f"⚠️ ANOMALY DETECTED: {row['symbol']} at {row['timestamp']} | MSE: {row['mse']:.6f}")

                        # Generate explanation
                        input_vector = row[FEATURE_COLUMNS]
                        explanation = generate_shap_lime_hybrid(
                            model=model_lstm,
                            scaler=scaler_lstm,
                            input_vector=input_vector,
                            feature_names=FEATURE_COLUMNS,
                            expected_timesteps=10
                        )

                        # Save explanation report to logs/explanations/
                        save_explanation_report(
                            symbol=row["symbol"],
                            timestamp=row["timestamp"],
                            input_vector=input_vector,
                            shap_lime_dict=explanation,
                            mse=row["mse"],
                            risk_score=row["risk_score"]
                        )

                        # Check for model drift by comparing rolling MSE trends
                        if detect_model_drift(pd.Series(mse)):
                            logger.warning("⚠️ Model drift detected! Consider retraining.")


                else:
                    logger.info(f"✅ Processed {len(df)} bars. No anomalies detected.")
            else:
                logger.info("⏳ No data available, waiting...")

        except Exception as e:
            logger.error(f"❌ Runtime error: {e}")

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()