import pandas as pd
import os

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def test_log_files_exist():
    assert os.path.exists(os.path.join(base_dir, "logs", "live_anomalies.csv"))
    assert os.path.exists(os.path.join(base_dir, "logs", "live_anomalies_lstm.csv"))

def test_log_data_format():
    log_path = os.path.join(base_dir, "logs", "live_anomalies.csv")

    # Handle inconsistent rows
    df = pd.read_csv(log_path, on_bad_lines="skip")

    assert "timestamp" in df.columns, "Missing 'timestamp' column"
    assert "is_anomaly" in df.columns, "Missing 'is_anomaly' column"
    assert len(df) > 0, "Log file is empty after loading"
