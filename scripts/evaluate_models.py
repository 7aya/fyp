import os
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib
matplotlib.use("TkAgg")  #  Use GUI-safe backend
import matplotlib.pyplot as plt
import csv



# === Paths ===
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
dense_model_path = os.path.join(base_dir, "models", "autoencoder.h5")
dense_scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
lstm_model_path = os.path.join(base_dir, "models", "lstm_autoencoder.h5")
lstm_scaler_path = os.path.join(base_dir, "models", "scaler_lstm.pkl")

# === Load Models and Scalers ===
dense_model = tf.keras.models.load_model(dense_model_path, compile=False)
dense_scaler = joblib.load(dense_scaler_path)
lstm_model = tf.keras.models.load_model(lstm_model_path, compile=False)
lstm_scaler = joblib.load(lstm_scaler_path)

# === Generate synthetic data with injected anomalies ===
def generate_synthetic_data(n=200, anomaly_fraction=0.1):
    np.random.seed(42)
    X_normal = np.random.normal(0, 1, size=(int(n * (1 - anomaly_fraction)), 5))
    X_anomaly = np.random.normal(5, 1, size=(int(n * anomaly_fraction), 5))
    X = np.vstack([X_normal, X_anomaly])
    y = np.array([0] * len(X_normal) + [1] * len(X_anomaly))
    return pd.DataFrame(X, columns=["Open", "High", "Low", "Close", "Volume"]), y

# === Compute MSEs ===
def compute_mse(model, scaler, X):
    X_scaled = scaler.transform(X)
    recon = model.predict(X_scaled, verbose=0)
    return np.mean((X_scaled - recon) ** 2, axis=1)

# === LSTM MSE ===
def compute_lstm_mse(model, scaler, X, timesteps=10):
    X_seq = np.tile(X, (1, timesteps)).reshape(X.shape[0], timesteps, X.shape[1])
    X_seq_flat = X_seq.reshape(-1, X.shape[1])
    X_scaled = scaler.transform(X_seq_flat).reshape(X.shape[0], timesteps, X.shape[1])
    recon = model.predict(X_scaled, verbose=0)
    return np.mean((X_scaled - recon) ** 2, axis=(1, 2))

# === Evaluate a model ===
def evaluate(mse, y_true, label):
    threshold = np.percentile(mse, 95)
    y_pred = mse > threshold
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"🔍 {label} - Precision: {precision:.2f}, Recall: {recall:.2f}, F1: {f1:.2f}")
    return precision, recall, f1

# === Run Evaluation ===
X, y_true = generate_synthetic_data()

mse_dense = compute_mse(dense_model, dense_scaler, X)
mse_lstm = compute_lstm_mse(lstm_model, lstm_scaler, X)

mse_ensemble = 0.5 * mse_dense + 0.5 * mse_lstm

results = {
    "Dense Autoencoder": evaluate(mse_dense, y_true, "Dense"),
    "LSTM Autoencoder": evaluate(mse_lstm, y_true, "LSTM"),
    "Ensemble Model": evaluate(mse_ensemble, y_true, "Ensemble"),
}

# === Export metrics to CSV ===
metrics_path = os.path.join(base_dir, "data", "model_scores.csv")
with open(metrics_path, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Model", "Precision", "Recall", "F1"])
    writer.writerow(["Dense", *results["Dense Autoencoder"]])
    writer.writerow(["LSTM", *results["LSTM Autoencoder"]])
    writer.writerow(["Ensemble", *results["Ensemble Model"]])

# === Plot ===
labels = list(results.keys())
metrics = ["Precision", "Recall", "F1-score"]
values = np.array(list(results.values())).T

plt.figure(figsize=(10, 5))
for i, metric in enumerate(metrics):
    plt.bar(np.arange(len(labels)) + i * 0.25, values[i], width=0.25, label=metric)

plt.xticks(np.arange(len(labels)) + 0.25, labels)
plt.ylabel("Score")
plt.title("Model Comparison on Synthetic Data (A/B Test)")
plt.legend()
plt.tight_layout()
plt.show()


