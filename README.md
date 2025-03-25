Perfect — here’s your complete, clean, and polished `README.md` for your GitHub repo:

---

```markdown
# 🧠 Real-Time Financial Anomaly Detection

![streamlit](https://img.shields.io/badge/UI-Streamlit-blue)
![fastapi](https://img.shields.io/badge/API-FastAPI-green)
![deployment](https://img.shields.io/badge/Deployment-Railway-purple)
![status](https://img.shields.io/badge/Status-Production-brightgreen)

A real-time anomaly detection system for high-frequency financial data using Autoencoders and LSTM-based deep learning models.

> ⚡ Built for streaming, explainability, and reliability.

---

## 🚀 Live Demo

- 📊 Streamlit Dashboard: **Real-time anomalies with model switching**
- 🧩 FastAPI Endpoint: [https://web-production-fefc.up.railway.app](https://web-production-fefc.up.railway.app)

---

## 📦 Features

- ✅ Real-time anomaly detection using Alpaca Market Data
- 🤖 Supports both **Autoencoder** and **LSTM Autoencoder** models
- 📈 Streamlit dashboard with live log visualizations and MSE histograms
- 🌐 FastAPI deployed on Railway with endpoints for:
  - `/` — Root check
  - `/anomalies` — Latest anomaly data
  - `/anomaly-summary` — Anomaly count and latest timestamp
- 🔄 Fallback mode for offline demo + testing
- 🧪 Fully tested pipeline: models, logs, streaming, and API

---

## 🧰 Tech Stack

| Component     | Tool/Library                          |
|---------------|----------------------------------------|
| API           | FastAPI                                |
| Dashboard     | Streamlit + Plotly                     |
| ML Models     | TensorFlow / Keras                     |
| Data Source   | Alpaca API (or fallback mode)          |
| Deployment    | Railway (FastAPI) + Local (Streamlit)  |
| Logging       | CSV-based streaming logs               |
| Testing       | Pytest                                 |

---

## 🧪 Running Tests

```bash
pytest tests/
```

Tests cover:

- ✅ API endpoints
- ✅ Model loading
- ✅ Log format
- ✅ Streaming scripts + fallback

---

## ⚙️ Running Locally

1. **Install requirements**

```bash
pip install -r requirements.txt
```

2. **Run FastAPI**

```bash
# For API on Railway or local testing
bash start.sh
```

3. **Run Streamlit Dashboard**

```bash
streamlit run visualization/live_dashboard.py
```

---

## 📂 Project Structure

```
├── models/                # Trained models and scalers (.h5, .pkl)
├── logs/                  # Streaming anomaly logs (csv)
├── scripts/               # Data streaming scripts (Autoencoder & LSTM)
├── visualization/         # Streamlit dashboards
├── tests/                 # Unit tests
├── api.py                 # FastAPI app
├── start.sh               # Startup script for Railway
├── requirements.txt
└── README.md              # You're here
```

---

## 💡 Future Work

- 🪙 Integrate more financial symbols
- 📉 WebSocket-based live updates
- 🧠 Extend to classification + anomaly types

---

## 🧑‍💻 Author

**Aya Bilal** — Final Year Project @ University of Sussex

---
