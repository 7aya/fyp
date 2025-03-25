import os
import tensorflow as tf
import joblib

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def test_autoencoder_model_loading():
    model_path = os.path.join(base_dir, "models", "autoencoder.h5")
    assert os.path.exists(model_path), f"File not found: {model_path}"
    model = tf.keras.models.load_model(model_path, compile=False)
    assert model is not None

def test_lstm_model_loading():
    model_path = os.path.join(base_dir, "models", "lstm_autoencoder.h5")
    assert os.path.exists(model_path), f"File not found: {model_path}"
    model = tf.keras.models.load_model(model_path, compile=False)
    assert model is not None

def test_scalers_exist():
    scaler1_path = os.path.join(base_dir, "models", "scaler.pkl")
    scaler2_path = os.path.join(base_dir, "models", "scaler_lstm.pkl")

    assert os.path.exists(scaler1_path), f"Scaler missing: {scaler1_path}"
    assert os.path.exists(scaler2_path), f"Scaler missing: {scaler2_path}"

    scaler1 = joblib.load(scaler1_path)
    scaler2 = joblib.load(scaler2_path)
    assert scaler1 is not None
    assert scaler2 is not None
