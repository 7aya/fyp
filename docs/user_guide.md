# 🧭 User Guide

This guide provides an overview of how to use the anomaly detection system, covering setup, live monitoring, and interpretation of results.

---

## 🚀 1. Getting Started

### ⚙️ Requirements
Ensure the following are installed:
- Python ≥ 3.9
- `tensorflow`, `joblib`, `pandas`, `matplotlib`, `shap`, `lime`, `fastapi`, `streamlit`, `alpaca-py`

### 📦 Installation
```bash
git clone https://github.com/yourusername/fyp-anomaly-detection.git
cd fyp-anomaly-detection
pip install -r requirements.txt
```

### 🔐 Environment Variables
Set Alpaca credentials:
```bash
export ALPACA_API_KEY=your_key
export ALPACA_SECRET_KEY=your_secret
```

Or add them to a `.env` file if using a runner script.

---

## 🧠 2. Running the System

### 📡 Real-Time Anomaly Detection
To launch the real-time streaming pipeline:
```bash
python scripts/stream_data.py
```

If the market is closed, the system will automatically fallback to synthetic demo data.

### 📊 Web Dashboard (Optional)
Launch the Streamlit interface:
```bash
streamlit run visualization/live_dashboard.py
```

Features:
- Visual anomaly plots
- SHAP, LIME, and hybrid explainability
- Real-time and historical logs

---

## 📈 3. Interpreting Results

### ✅ Log File
Detected anomalies are saved to:
```
logs/live_anomalies.csv
```

Each row includes:
- Timestamp, symbol, Open/High/Low/Close/Volume
- Anomaly flag (`is_anomaly`)
- Mean squared error (MSE)
- Risk score (scaled anomaly severity)

### 🧾 Explanations
Each anomaly also has an explanation file:
```
logs/explanations/{symbol}_{timestamp}.json
```

This contains:
- SHAP, LIME, and Combined scores per feature
- Input values
- Risk metadata

Example:
```json
{
  "symbol": "AAPL",
  "timestamp": "2025-03-01T14:33:00",
  "mse": 123456.78,
  "risk_score": 0.87,
  "top_features": {
    "Close": {
      "value": 175.2,
      "shap": -64.2,
      "lime": 92.5,
      "combined": 14.1
    }
  }
}
```

---

## 🛠 4. Optional Features

| Feature                     | Command                                           |
|-----------------------------|---------------------------------------------------|
| Inject synthetic anomalies  | `python tests/test_with_synthetic_data.py`       |
| Explanation metrics export  | `python tests/test_evaluate_explanations.py`     |
| API deployment              | `uvicorn api:app --reload`                       |
| Run test suite              | `bash scripts/run_tests.sh`                      |

---

## 👥 Stakeholder Use Cases

- **Analyst** – Monitors anomalies and interprets insights via the dashboard.
- **Compliance Officer** – Reviews regulatory explanation logs in `/logs/explanations/` for auditability.
- **Developer** – Maintains and extends models, retrains using `train_ltsm.py`, and tunes detection thresholds.


---

## 📎 Helpful Files

| Path                               | Purpose                                     |
|------------------------------------|---------------------------------------------|
| `logs/live_anomalies.csv`          | Primary anomaly log                         |
| `logs/explanations/*.json`         | Per-anomaly SHAP-LIME explanations          |
| `data/explanation_metrics.csv`     | Evaluation metrics for explanation quality  |
| `notebooks/`                       | Experimentation and design analysis         |
| `models/ensemble_detector.py`      | Core ensemble logic                         |

---

## 📌 Troubleshooting

| Problem                      | Fix                                               |
|------------------------------|----------------------------------------------------|
| No anomalies detected        | Inject synthetic ones with `test_with_synthetic_data.py` |
| SHAP warning about feature names | This is expected due to LSTM reshaping |
| API not responding           | Check model paths and Alpaca credentials          |

---

## ✅ Summary

This user guide equips you with all tools to run, monitor, interpret, and evaluate the anomaly detection system. For advanced insights or regulatory needs, refer to the `docs/` directory and the exported explanation metrics.

