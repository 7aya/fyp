"""
ensemble_detector.py

This module implements anomaly score fusion by aggregating predictions
from multiple autoencoder-based models (e.g., Dense and LSTM architectures)
into a unified ensemble score. Additionally, it supports adaptive
thresholding for detecting anomalies dynamically.
"""


import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import os

def load_models_and_scalers(base_dir="models"):
    model_dense = tf.keras.models.load_model(os.path.join(base_dir, "autoencoder.h5"))
    model_lstm = tf.keras.models.load_model(os.path.join(base_dir, "lstm_autoencoder.h5"))

    scaler_dense = joblib.load(os.path.join(base_dir, "scaler.pkl"))
    scaler_lstm = joblib.load(os.path.join(base_dir, "scaler_lstm.pkl"))

    return (model_dense, scaler_dense), (model_lstm, scaler_lstm)

def reshape_lstm_input(data, timesteps):
    """Reshape data for LSTM: (samples, timesteps, features)"""
    return np.tile(data, (1, timesteps, 1))

def get_anomaly_score(model, scaler, X, is_lstm=False, timesteps=10):
    """Compute anomaly scores using reconstruction error (MSE)"""
    if is_lstm:
        X_seq = reshape_lstm_input(X, timesteps)
        X_scaled = scaler.transform(X_seq[0]).reshape(1, timesteps, -1)
    else:
        X_scaled = scaler.transform(X)
    X_pred = model.predict(X_scaled, verbose=0)
    if is_lstm:
        mse = np.mean(np.square(X_scaled - X_pred), axis=(1, 2))
    else:
        mse = np.mean(np.square(X_scaled - X_pred), axis=1)
    return mse

def predict_anomaly_scores_ensemble(X, model_dense, scaler_dense, model_lstm, scaler_lstm, timesteps=10):
    scores_dense = get_anomaly_score(model_dense, scaler_dense, X, is_lstm=False)
    scores_lstm = get_anomaly_score(model_lstm, scaler_lstm, X, is_lstm=True, timesteps=timesteps)
    return (scores_dense + scores_lstm) / 2

def adaptive_thresholding(scores, window=50, multiplier=3):
    """Detect anomalies using rolling stats (like z-score method)"""
    rolling_mean = pd.Series(scores).rolling(window=window, min_periods=1).mean()
    rolling_std = pd.Series(scores).rolling(window=window, min_periods=1).std()
    threshold = rolling_mean + multiplier * rolling_std
    return scores > threshold

def detect_anomalies_ensemble(X, model_dense, scaler_dense, model_lstm, scaler_lstm, timesteps=10):
    scores = predict_anomaly_scores_ensemble(X, model_dense, scaler_dense, model_lstm, scaler_lstm, timesteps)
    is_anomaly = adaptive_thresholding(scores)
    return scores, is_anomaly
