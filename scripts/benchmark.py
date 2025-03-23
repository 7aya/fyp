import time
import os
import requests
import numpy as np
import tensorflow as tf
import joblib

#  Get absolute paths to avoid FileNotFoundError
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "autoencoder.h5")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

#  Check if the model exists before loading
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Error: Model file not found at {MODEL_PATH}. Run `models/anomaly_detection.py` first.")

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        f"❌ Error: Scaler file not found at {SCALER_PATH}. Run `utils/data_preprocessing.py` first.")

#  Load trained autoencoder and scaler
autoencoder = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def benchmark_api():
    """Test response time of API."""
    start_time = time.time()
    try:
        response = requests.get("http://127.0.0.1:5050/anomalies", timeout=5)
        response.raise_for_status()
        end_time = time.time()
        print(f"✅ API response time: {end_time - start_time:.4f} seconds")
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ API request failed: {e}")
        return None


def benchmark_model():
    """Test ML model inference speed."""
    test_data = np.random.rand(1, 5)  # Simulated input
    test_data_scaled = scaler.transform(test_data)

    start_time = time.time()
    autoencoder.predict(test_data_scaled)
    end_time = time.time()

    print(f"✅ Model inference time: {end_time - start_time:.6f} seconds")


if __name__ == "__main__":
    print("🚀 Running benchmarks...")

    # ✅ Ensure API is running before benchmarking
    print("🔄 Checking if API is running...")
    api_response = benchmark_api()
    if api_response is None:
        print("❌ API benchmark skipped (server not responding). Start the API first using `python api.py`.")
    else:
        print("✅ API benchmark completed successfully.")

    # ✅ Run Model Benchmark
    benchmark_model()
