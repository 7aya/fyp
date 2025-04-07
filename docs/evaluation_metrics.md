# 📊 Evaluation Metrics

This section outlines the key quantitative metrics used to evaluate model performance, explanation quality, and system reliability for the real-time financial anomaly detection system.

---

## 🔍 1. Model Performance Metrics

Each model (Dense Autoencoder, LSTM Autoencoder, and Ensemble) is evaluated using standard classification metrics, computed against synthetic data with ground-truth anomalies:

| Metric      | Description                                                              |
|-------------|--------------------------------------------------------------------------|
| **Precision** | Proportion of predicted anomalies that are actually true anomalies.     |
| **Recall**    | Proportion of true anomalies that were successfully detected.           |
| **F1 Score**  | Harmonic mean of precision and recall. Balances false positives/negatives.|

```plaintext
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * (Precision * Recall) / (Precision + Recall)
```

✔ Results exported to: `data/model_scores.csv`

---

## 🧠 2. Explanation Evaluation (SHAP-LIME)

To ensure explanations are both trustworthy and useful for regulators and stakeholders, we compute the following:

| Metric        | Description                                                                 |
|---------------|-----------------------------------------------------------------------------|
| **Fidelity**   | Correlation between SHAP and LIME attributions (how aligned they are).      |
| **Sparsity**   | Percentage of features with negligible attribution (simplicity of output). |
| **Consistency**| Average difference between SHAP and LIME values across top features.       |

✔ Results exported to: `data/explanation_metrics.csv`

---

## 🧪 3. Synthetic Testing

Synthetic anomalies are injected into otherwise clean data to simulate real-world market shocks:

- Sudden price drops or spikes (on `Close`)
- Extreme volume surges (on `Volume`)

This allows the model to be evaluated in a **controlled yet realistic environment**, measuring:

- Detection accuracy on injected anomalies
- Robustness to false positives

✔ Sample files:
- `data/sample_clean_data.csv`
- `data/sample_with_anomalies.csv`

---

## ⚡ 4. System-Level Metrics

During live streaming mode (`scripts/stream_data.py`), the following are logged:

| Metric         | Description                                     |
|----------------|-------------------------------------------------|
| **Throughput** | Total bars processed per interval               |
| **Latency**    | Time taken per batch (avg milliseconds)         |
| **Anomaly Rate** | % of bars flagged as anomalous               |
| **Drift Alerts** | Triggered when model error distribution shifts|

✔ Real-time logs:
- `logs/performance.log`
- Console logs printed every 5-bar window

---

## 📈 Visualisations

Evaluation results are also visualised for clarity:

- Model comparison bar charts (`evaluate_models.py`)
- Explanation breakdown in Streamlit dashboard
- Risk score colour scales in anomaly logs

---

## 📁 Artifacts Produced

| File                                | Purpose                        |
|-------------------------------------|--------------------------------|
| `data/model_scores.csv`             | A/B test of model types        |
| `data/explanation_metrics.csv`      | Explanation fidelity & clarity|
| `logs/live_anomalies.csv`           | Timestamped anomaly stream    |
| `logs/explanations/*.json`          | Per-anomaly SHAP+LIME reports |

