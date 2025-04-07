# 📈 Financial Anomaly Detection with Explainable AI (FYP 2025)

A real-time anomaly detection system for high-frequency financial data using an ensemble of Dense and LSTM autoencoders with SHAP-LIME hybrid explanations, adaptive thresholds, and regulator-ready reports.

---

## 🔍 Project Overview

- **Type:** Final Year Project — BSc Computer Science & AI, University of Sussex  
- **Objective:** Detect and explain financial anomalies in real-time  
- **Core Tech:** Python · TensorFlow · Streamlit · FastAPI · Alpaca API

---

## 🧠 Key Features

- ✅ **Ensemble Detection**: Dense + LSTM Autoencoders  
- ✅ **Adaptive Thresholding**: Market-aware anomaly scores  
- ✅ **Explainability**: SHAP + LIME Hybrid Explanations  
- ✅ **Regulator Mode**: Auto-saves JSON audit logs  
- ✅ **Risk Scoring**: Quantifies severity of anomalies  
- ✅ **Real-Time Streaming**: With Alpaca fallback  
- ✅ **Evaluation Tools**: Fidelity, Sparsity, A/B testing

---

## 🏗️ Project Structure

📁 `models/` — Training, Explainability, and Hybrid Ensemble  
📁 `scripts/` — Evaluation, Benchmarking, Streaming Pipeline  
📁 `visualization/` — Dashboards and Visual Explanations  
📁 `tests/` — Unit, integration, and explanation tests  
📁 `data/` — Synthetic data, evaluation scores, injected anomalies  
📁 `logs/` — Live detections and SHAP-LIME reports  
📁 `docs/` — Architecture, regulatory notes, and evaluation metrics  

> System diagram in [`docs/architecture.md`](docs/architecture.md)

---

## 🚀 Getting Started

### 1. Clone & install dependencies

```bash
git clone https://github.com/your/repo.git
cd fyp
pip install -r requirements.txt
```

### 2. Run real-time anomaly detection

```bash
python scripts/stream_data.py
```

### 3. Launch Streamlit dashboard

```bash
streamlit run visualization/live_dashboard.py
```

---

## 🧪 Evaluation & Testing

Evaluate detection performance and explanation quality:

```bash
python scripts/evaluate_models.py
python tests/test_with_synthetic_data.py
```

### 📤 Exported Results:

- `data/model_scores.csv` – Dense, LSTM, Ensemble comparison  
- `data/explanation_metrics.csv` – Fidelity, Sparsity, Consistency  
- `logs/live_anomalies.csv` – Streaming detections  
- `logs/explanations/` – Saved SHAP-LIME JSON reports  

---

## 📂 Files of Interest

| File | Purpose |
|------|---------|
| `stream_data.py` | Main pipeline: real-time inference + logging |
| `hybrid_explainer.py` | SHAP-LIME fusion explanation logic |
| `evaluate_models.py` | Performance on synthetic benchmark |
| `test_with_synthetic_data.py` | Inject + evaluate synthetic anomalies |
| `live_dashboard.py` | Streamlit UI for real-time anomalies |
| `logs/explanations/` | Regulator-ready SHAP-LIME reports |

---

## 🚨 Innovation Highlights

- 💡 SHAP-LIME hybrid interpretability
- 📊 Adaptive rolling anomaly thresholds
- 🧪 Synthetic anomaly injection for robust testing
- 🧠 Real-time ensemble scoring
- 📝 Regulator mode with JSON audit trails

---