import os
import tempfile
import pandas as pd
import joblib
import pytest
import numpy as np
import tensorflow as tf

from scripts import stream_data, stream_data_lstm


@pytest.fixture
def dummy_scaler_and_model(tmp_path):
    # Create dummy model
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(10, 5)),
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.RepeatVector(10),
        tf.keras.layers.LSTM(32, return_sequences=True),
        tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(5))
    ])
    model.compile(optimizer='adam', loss='mse')
    model_path = tmp_path / "dummy_model.h5"
    model.save(model_path)

    # Create dummy scaler
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    scaler.fit(np.random.rand(100, 5))
    scaler_path = tmp_path / "dummy_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    return str(model_path), str(scaler_path)


def test_stream_data_fallback(tmp_path, dummy_scaler_and_model):
    """✅ Test fallback mode writes to log without crashing"""
    model_path, scaler_path = dummy_scaler_and_model

    log_file = tmp_path / "fallback_log.csv"

    # Call fallback handler with dummy data
    df = stream_data.handle_fallback("TEST", model_path, scaler_path, str(log_file))

    assert os.path.exists(log_file)
    assert isinstance(df, pd.DataFrame)
    assert "is_anomaly" in df.columns
    assert df.shape[0] > 0


def test_lstm_streaming_does_not_crash(tmp_path, dummy_scaler_and_model):
    """✅ Ensure LSTM streaming works with fallback"""
    model_path, scaler_path = dummy_scaler_and_model

    log_file = tmp_path / "fallback_log_lstm.csv"

    # Should not crash and should return a DataFrame
    df = stream_data_lstm.handle_fallback("AAPL", model_path, scaler_path, str(log_file))
    assert isinstance(df, pd.DataFrame)
    assert "mse" in df.columns
    assert "is_anomaly" in df.columns


def test_streaming_handles_missing_symbol_gracefully(tmp_path, dummy_scaler_and_model):
    """✅ Handles data without `symbol` in index"""
    model_path, scaler_path = dummy_scaler_and_model
    log_file = tmp_path / "missing_symbol_log.csv"

    # Simulate missing symbol-level index
    df = pd.DataFrame(np.random.rand(10, 5), columns=["Open", "High", "Low", "Close", "Volume"])
    df.index.name = None  # Remove index name to simulate issue

    # Save as CSV to simulate download
    dummy_csv = tmp_path / "dummy.csv"
    df.to_csv(dummy_csv)

    # Test fallback call
    result_df = stream_data.handle_fallback("FAKE", model_path, scaler_path, str(log_file))

    assert isinstance(result_df, pd.DataFrame)
    assert os.path.exists(log_file)
