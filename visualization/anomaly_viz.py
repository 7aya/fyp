import os
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import matplotlib

matplotlib.use("TkAgg")  # ✅ Fixes PyCharm's Matplotlib backend issue
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def load_model_and_data():
    """
    Load the trained Autoencoder model, scaler, and dataset for visualization.
    """
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    data_path = os.path.join(base_dir, "data", "processed_data_with_features.csv")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Error: {model_path} not found. Run `models/anomaly_detection.py` first.")

    autoencoder = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    original_data = df.copy()

    # ✅ Use only the features the model was trained on
    features_used = scaler.feature_names_in_  # Automatically gets ["Open", "High", "Low", "Close", "Volume"]
    df_filtered = df[list(features_used)]
    data_scaled = scaler.transform(df_filtered)

    return autoencoder, scaler, original_data, data_scaled


def detect_anomalies(autoencoder, data_scaled, threshold=None):
    """
    Detect anomalies using the trained Autoencoder.
    """
    reconstructions = autoencoder.predict(data_scaled)
    mse = np.mean(np.power(data_scaled - reconstructions, 2), axis=1)

    if threshold is None:
        threshold = np.percentile(mse, 95)  # Dynamically set threshold

    anomalies = mse > threshold
    return anomalies, mse, threshold


def plot_anomalies(original_data, anomalies):
    """
    Plot stock price data with detected anomalies.
    """
    print("🔍 Plotting stock prices with anomalies...")

    timestamps = original_data['timestamp']
    close_prices = original_data['Close']
    anomaly_points = close_prices[anomalies]

    plt.figure(figsize=(12, 6))
    plt.plot(timestamps, close_prices, label="Close Price", color="blue", alpha=0.7)
    plt.scatter(timestamps[anomalies], anomaly_points, color="red", marker="o", label="Anomaly", s=50)

    plt.title("📈 Stock Price with Detected Anomalies")
    plt.xlabel("Timestamp")
    plt.ylabel("Close Price")
    plt.legend()

    plt.xticks(rotation=45)
    plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_reconstruction_error(timestamps, mse, threshold):
    """
    Plot reconstruction error over time with anomaly threshold.
    """
    print("🔍 Plotting reconstruction error...")

    plt.figure(figsize=(12, 4))
    plt.plot(timestamps, mse, label="Reconstruction Error", color="orange")
    plt.axhline(y=threshold, color='red', linestyle='--', label="Threshold")

    plt.title("🔧 Reconstruction Error Over Time")
    plt.xlabel("Timestamp")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend()

    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    autoencoder, scaler, original_data, data_scaled = load_model_and_data()

    anomalies, mse, threshold = detect_anomalies(autoencoder, data_scaled)

    # Visualizations
    plot_anomalies(original_data, anomalies)
    plot_reconstruction_error(original_data["timestamp"], mse, threshold)

    print("✅ Anomaly visualizations completed.")
