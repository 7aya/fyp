# System Architecture Overview

## Introduction
This document provides an overview of the architecture and structure of the **Financial Anomaly Detection System**. The system is designed to detect anomalies in **high-frequency financial data**, providing **real-time anomaly detection, explainability, and visualization**.

---

## System Components

The system is composed of the following **key components**:

###  **1. Data Pipeline**
- **Source:** Data is fetched from **Yahoo Finance (`yfinance`)** (real-time integration with Alpaca).
- **Processing:** Data is preprocessed (cleaning, scaling, and feature engineering).
- **Storage:** Processed data is stored in **`data/` directory**.

###  **2. Machine Learning Models**
- **Anomaly Detection Model:** Uses an **Autoencoder (Keras & TensorFlow)**.
- **Explainability:** SHAP & LIME are used to explain detected anomalies.

###  **3. Visualization & Dashboard**
- **`visualization/dashboard.py`**: Interactive dashboard for anomaly monitoring.
- **`visualization/anomaly_viz.py`**: Graphical visualization of detected anomalies.
- **`visualization/explanation_viz.py`**: Visualization for SHAP/LIME model explainability.

###  **4. API & Real-Time Access**
- **`api.py`**: Flask API to access anomaly detection results.
- **`tests/test_integration.py`**: Ensures API is working correctly.

### **5. Evaluation & Monitoring**
- **Performance Metrics:** Precision, Recall, F1-score (via `utils/evaluation.py`).
- **System Performance Monitoring (`utils/performance_monitor.py`)**: Logs API & model speed.

---

## Project Folder Structure
```
fyp/
├── .gitignore
├── api.py
├── main.py
├── Procfile
├── README.md
├── requirements.txt
├── setup.py
├── start.sh

├── config/
│   ├── logging_config.yaml
│   ├── model_config.yaml
│   └── system_config.yaml

├── data/
│   ├── preprocessed_data.csv
│   ├── preprocessed_data_with_features.csv
│   └── raw_data.csv

├── docs/
│   ├── architecture.md
│   ├── evaluation_metrics.md
│   ├── regulatory_compliance.md
│   └── user_guide.md

├── logs/
│   ├── live_anomalies.csv
│   ├── live_anomalies_lstm.csv
│   └── performance.log

├── models/
│   ├── anomaly_detection.py
│   ├── autoencoder.h5
│   ├── explainability.py
│   ├── lstm_autoencoder.h5
│   ├── scaler.pkl
│   ├── scaler_lstm.pkl
│   ├── temporal_features.py
│   └── train_ltsm.py

├── notebooks/
│   ├── anomaly_detection_experiment.ipynb
│   ├── explainability_experiment.ipynb
│   ├── performance_analysis.ipynb
│   └── user_study_results.ipynb

├── scripts/
│   ├── benchmark.py
│   ├── benchmark_latency.py
│   ├── run_tests.sh
│   ├── setup.sh
│   ├── stream_data.py
│   └── stream_data_lstm.py

├── tests/
│   ├── test_api_endpoints.py
│   ├── test_explainability.py
│   ├── test_integration.py
│   ├── test_log_loading.py
│   ├── test_model_loading.py
│   ├── test_models.py
│   ├── test_performance.py
│   └── test_streaming_scripts.py

├── utils/
│   ├── data_preprocessing.py
│   ├── evaluation.py
│   └── performance_monitor.py

└── visualization/
    ├── anomaly_viz.py
    ├── dashboard.py
    ├── explainability_viz.py
    └── live_dashboard.py


---

## Data Flow & Workflow

### ** Step-by-Step Workflow**
1️⃣ **Fetch real-time financial data** from Yahoo Finance (`utils/data_preprocessing.py`).  
2️⃣ **Preprocess the data** (handling missing values, scaling, feature extraction).  
3️⃣ **Train the anomaly detection model** (`models/anomaly_detection.py`).  
4️⃣ **Detect anomalies** and store the results.  
5️⃣ **Use SHAP/LIME to explain anomalies** (`models/explainability.py`).  
6️⃣ **Serve results via Flask API** (`api.py`).  
7️⃣ **Monitor & visualize anomalies** via **Streamlit dashboard** (`visualization/dashboard.py`).  

---

## Future Improvements
✅ **Improve visualization** in the Streamlit dashboard.  
✅ **Add real-time streaming** market data integration (Alpaca/Binance API).  
✅ **Deploy API to AWS/GCP** for real-time anomaly detection.  
✅ **Enhance model performance** using LSTM or Transformer-based anomaly detection.  

---

## Conclusion
This document outlines the **high-level architecture** of the **Financial Anomaly Detection System**. The system integrates **machine learning, real-time market data, API services, and explainability techniques** to provide financial professionals with a robust **anomaly detection and monitoring tool**.

