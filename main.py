import os
import subprocess

print("🚀 Starting Financial Anomaly Detection System...")

# ✅ Run data preprocessing
print("📊 Preprocessing data...")
subprocess.run(["python", "utils/data_preprocessing.py"])

# ✅ Run anomaly detection
print("🔍 Running anomaly detection...")
subprocess.run(["python", "models/anomaly_detection.py"])

# ✅ Run SHAP explainability (if fixed)
print("🧠 Running SHAP explainability...")
subprocess.run(["python", "models/explainability.py"])

# ✅ Start API
print("🌍 Starting API...")
subprocess.run(["python", "api.py"])
