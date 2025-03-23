import os
import requests
import tensorflow as tf

# ✅ Define absolute paths to avoid "file not found" errors
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "autoencoder.h5")
API_URL = "http://127.0.0.1:5050/anomalies"  # Ensure API is running before testing

def test_api():
    """Test if the API is running and returning a valid response."""
    print("🚀 Running API test...")
    try:
        response = requests.get(API_URL, timeout=5)
        assert response.status_code == 200, f"❌ API returned status {response.status_code}"
        assert isinstance(response.json(), list), "❌ API response is not a list!"
        print("✅ API test passed!")
    except requests.exceptions.ConnectionError:
        raise RuntimeError("❌ API is not running! Start it using `python api.py` or `gunicorn --bind 0.0.0.0:5050 api:app`.")

def test_model():
    """Test if the anomaly detection model loads successfully."""
    print("🚀 Running Model test...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ Model file missing: {MODEL_PATH}. Run `python models/anomaly_detection.py` first.")

    try:
        autoencoder = tf.keras.models.load_model(MODEL_PATH)
        assert autoencoder is not None, "❌ Autoencoder model failed to load!"
        print("✅ Model test passed!")
    except Exception as e:
        raise RuntimeError(f"❌ Model loading failed! Error: {e}")

if __name__ == "__main__":
    test_api()
    test_model()
