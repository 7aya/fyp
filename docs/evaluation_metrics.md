# Evaluation Metrics for Anomaly Detection

## Overview
To assess the performance of our **financial anomaly detection system**, we use multiple evaluation metrics that measure accuracy, recall, precision, and interpretability of detected anomalies. These metrics ensure that our model is reliable for real-world financial applications.

## Key Metrics

### 1. **Reconstruction Error (MSE - Mean Squared Error)**
- Measures how well the autoencoder reconstructs input data.
- High reconstruction error suggests a potential anomaly.
- Formula:
  \[ MSE = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat{x}_i)^2 \]

### 2. **Threshold-Based Detection (Dynamic Percentile Approach)**
- We set an anomaly threshold using the **95th percentile of reconstruction errors**.
- Any sample exceeding this threshold is labeled an anomaly.

### 3. **Precision, Recall, and F1-Score**
- **Precision**: Measures how many detected anomalies are actually correct.
  \[ Precision = \frac{TP}{TP + FP} \]

- **Recall**: Measures how many actual anomalies were successfully detected.
  \[ Recall = \frac{TP}{TP + FN} \]

- **F1-Score**: The harmonic mean of precision and recall.
  \[ F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall} \]

### 4. **Receiver Operating Characteristic (ROC) & AUC**
- Plots **True Positive Rate (TPR) vs. False Positive Rate (FPR)** at different threshold levels.
- **AUC (Area Under the Curve)** quantifies model performance:
  - **AUC = 1.0** → Perfect classifier.
  - **AUC = 0.5** → No better than random guessing.

### 5. **False Positive Rate (FPR) & False Negative Rate (FNR)**
- **False Positives (FPs)**: Normal transactions incorrectly flagged as anomalies.
- **False Negatives (FNs)**: Real anomalies missed by the model.
- Our goal is to **minimize both** while maintaining a high detection rate.

## Explainability & Interpretability
- **SHAP (SHapley Additive Explanations)** is used to interpret how each feature influences the model's anomaly detection.
- **LIME (Local Interpretable Model-agnostic Explanations)** helps generate explanations for individual predictions.

## Real-World Considerations
- **Market Noise:** The model should differentiate between normal market fluctuations and true anomalies.
- **Latency & Speed:** Our model should provide real-time anomaly detection without delays.
- **Business Impact:** False positives can lead to unnecessary actions, while false negatives can miss critical financial fraud.

---
### Summary
- We evaluate the model using **MSE, Precision, Recall, F1-score, and AUC-ROC**.
- **Threshold-based anomaly detection** ensures dynamic adaptability.
- **SHAP & LIME** provide model explainability to financial professionals.
- **Real-world constraints** such as latency and market noise are considered.
