
# 📐 System Architecture

This project presents a real-time anomaly detection system for high-frequency financial data using ensemble deep learning models (Dense and LSTM Autoencoders) and explainability via SHAP and LIME.

---

## 🧱 Key Components

| Component                  | Description                                                                 |
|----------------------------|-----------------------------------------------------------------------------|
| **Data Ingestion**         | Fetches 1-minute candlestick data from Alpaca API (or synthetic fallback). |
| **Preprocessing**          | Normalizes features using fitted `StandardScaler`s for Dense & LSTM models.|
| **Anomaly Detection**      | Uses both Dense and LSTM Autoencoders, then combines MSE scores.           |
| **Adaptive Thresholding**  | Computes dynamic threshold using rolling mean + std deviation.             |
| **Ensemble Risk Scoring**  | Generates risk score based on anomaly severity.                            |
| **Explainability Layer**   | Provides SHAP, LIME, and hybrid explanations for anomalies.                |
| **Streaming & Logging**    | Processes live streams, logs anomalies to CSV + JSON for auditability.     |
| **Visual Dashboard**       | Streamlit dashboard visualizes prices, anomalies, and explanation metrics.  |

---

## 🔄 Real-Time Processing Pipeline

```plaintext
┌───────────────┐
│ Alpaca API    │
└──────┬────────┘
       │
       ▼
┌───────────────┐
│ Preprocessing │ ◄─────────────┐
└──────┬────────┘               │
       ▼                        │
┌──────────────┐      ┌─────────▼────────┐
│ Dense AE     │      │ LSTM AE         │
│ MSE (2D)     │      │ MSE (3D)        │
└────┬─────────┘      └────────┬────────┘
     ▼                         ▼
     └───► Ensemble Score ◄────┘
             │
             ▼
  Adaptive Threshold + Risk Score
             │
             ▼
  SHAP + LIME + Hybrid Explanations
             │
             ▼
   Log CSVs + JSON for regulators
             │
             ▼
       Streamlit Dashboard
```


## ⚙️ Technologies Used

| Layer                    | Technology             |
|--------------------------|------------------------|
| Data Source              | Alpaca API (IEX feed)  |
| Models                   | TensorFlow / Keras     |
| Scaling                  | Scikit-learn           |
| Visualisation            | Matplotlib, Streamlit  |
| Explanation              | SHAP, LIME             |
| Backend API              | FastAPI (deployed via Railway) |
| Logging & Persistence    | CSV, JSON, Local Files |
| Testing                  | Pytest                 |

---

## 🧠 Model Summary

- **Dense Autoencoder**: Learns normal behaviour from flattened price/volume data.
- **LSTM Autoencoder**: Captures sequential patterns over a 10-timestep window.
- **Ensemble Detection**: Averages both MSE scores for robust anomaly decisions.
- **SHAP-LIME Hybrid**: Offers regulator-friendly explanation breakdowns.

---

## 📁 Logs & Artifacts

| Output                           | Description                            |
|----------------------------------|----------------------------------------|
| `logs/live_anomalies.csv`        | All processed bars with MSE, anomaly.  |
| `logs/explanations/*.json`       | Per-anomaly SHAP-LIME breakdowns.      |
| `data/explanation_metrics.csv`   | SHAP-LIME fidelity, sparsity, etc.     |

---

## 🧪 Offline + Real-Time Compatible

The architecture supports:
- ✅ Synthetic + preprocessed test mode (for reproducibility).
- ✅ Real-time streaming from market feed.
- ✅ Fall-back and drift detection mechanisms.

