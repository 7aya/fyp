# System Architecture Overview

## 1️⃣ Introduction
This document provides an overview of the architecture and structure of the **Financial Anomaly Detection System**. The system is designed to detect anomalies in **high-frequency financial data**, providing **real-time anomaly detection, explainability, and visualization**.

---

## 2️⃣ System Components

The system is composed of the following **key components**:

### 🏗 **1. Data Pipeline**
- **Source:** Data is fetched from **Yahoo Finance (`yfinance`)** (real-time integration with Alpaca/Binance is planned).
- **Processing:** Data is preprocessed (cleaning, scaling, and feature engineering).
- **Storage:** Processed data is stored in **`data/` directory**.

### 🧠 **2. Machine Learning Models**
- **Anomaly Detection Model:** Uses an **Autoencoder (Keras & TensorFlow)**.
- **Explainability:** SHAP & LIME are used to explain detected anomalies.

### 📊 **3. Visualization & Dashboard**
- **`visualization/dashboard.py`**: Interactive dashboard for anomaly monitoring.
- **`visualization/anomaly_viz.py`**: Graphical visualization of detected anomalies.
- **`visualization/explanation_viz.py`**: Visualization for SHAP/LIME model explainability.

### 🌍 **4. API & Real-Time Access**
- **`api.py`**: Flask API to access anomaly detection results.
- **`tests/test_integration.py`**: Ensures API is working correctly.

### 📈 **5. Evaluation & Monitoring**
- **Performance Metrics:** Precision, Recall, F1-score (via `utils/evaluation.py`).
- **System Performance Monitoring (`utils/performance_monitor.py`)**: Logs API & model speed.

---

## 3️⃣ Project Folder Structure
```
fyp/
├── data/                       # Raw and processed financial data
│   ├── raw_data.csv            # Unprocessed data from Yahoo Finance
│   ├── processed_data.csv      # Cleaned & preprocessed dataset
│   ├── processed_data_with_features.csv  # Data with additional features
│
├── models/                     # Machine learning models
│   ├── anomaly_detection.py    # Autoencoder-based anomaly detection
│   ├── explainability.py       # SHAP/LIME explainability
│   ├── temporal_features.py    # Temporal feature extraction
│   ├── autoencoder.h5          # Saved trained autoencoder model
│   ├── scaler.pkl              # Scaler object for normalizing data
│
├── utils/                      # Helper scripts
│   ├── data_preprocessing.py   # Data cleaning and transformation
│   ├── evaluation.py           # Computes model performance metrics
│   ├── performance_monitor.py  # Monitors system performance
│
├── visualization/              # Data visualization scripts
│   ├── dashboard.py            # Streamlit dashboard for real-time insights
│   ├── anomaly_viz.py          # Anomaly detection visualizations
│   ├── explanation_viz.py      # SHAP & LIME visualizations
│
├── tests/                      # Unit and integration tests
│   ├── test_models.py          # Unit tests for anomaly detection models
│   ├── test_explainability.py  # Ensures SHAP/LIME explanations work
│   ├── test_integration.py     # Ensures API and ML models work correctly
│
├── scripts/                    # Utility scripts
│   ├── benchmark.py            # Tests model inference & API response speed
│
├── api.py                      # Flask API for serving anomaly detection results
├── main.py                     # Entry point to run the full system
│
├── config/                     # Configuration files
│   ├── model_config.yaml       # Model hyperparameters
│   ├── system_config.yaml      # System-wide settings
│
├── docs/                       # Documentation
│   ├── architecture.md         # System overview (THIS DOCUMENT)
│   ├── evaluation_metrics.md   # How anomalies are evaluated
│   ├── user_guide.md           # Usage instructions for the system
│   ├── regulatory_compliance.md # Ethical & financial regulations
│
├── notebooks/                  # Jupyter Notebooks for experiments
│
├── requirements.txt            # List of Python dependencies
├── README.md                   # Project description
```

---

## 4️⃣ Data Flow & Workflow

### **📌 Step-by-Step Workflow**
1️⃣ **Fetch real-time financial data** from Yahoo Finance (`utils/data_preprocessing.py`).  
2️⃣ **Preprocess the data** (handling missing values, scaling, feature extraction).  
3️⃣ **Train the anomaly detection model** (`models/anomaly_detection.py`).  
4️⃣ **Detect anomalies** and store the results.  
5️⃣ **Use SHAP/LIME to explain anomalies** (`models/explainability.py`).  
6️⃣ **Serve results via Flask API** (`api.py`).  
7️⃣ **Monitor & visualize anomalies** via **Streamlit dashboard** (`visualization/dashboard.py`).  

---

## 5️⃣ Future Improvements
✅ **📊 Improve visualization** in the Streamlit dashboard.  
✅ **📡 Add real-time streaming** market data integration (Alpaca/Binance API).  
✅ **☁️ Deploy API to AWS/GCP** for real-time anomaly detection.  
✅ **🔍 Enhance model performance** using LSTM or Transformer-based anomaly detection.  

---

## 📌 Conclusion
This document outlines the **high-level architecture** of the **Financial Anomaly Detection System**. The system integrates **machine learning, real-time market data, API services, and explainability techniques** to provide financial professionals with a robust **anomaly detection and monitoring tool**.

