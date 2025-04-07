
# 📋 Regulatory & Ethical Compliance

This section outlines how the anomaly detection system aligns with financial regulations, industry standards, and ethical AI practices.

---

## ✅ 1. Financial Regulation Compliance

| Area                     | Implementation                                                              |
|--------------------------|------------------------------------------------------------------------------|
| **Auditability**         | All anomaly decisions are saved with timestamp, symbol, and risk score.     |
| **Explanation Logging**  | Each anomaly is explained via SHAP-LIME and saved to `/logs/explanations/`.|
| **Data Integrity**       | Source data is pulled securely from Alpaca API.                             |
| **Anomaly Reports**      | Generated as `.json` files suitable for compliance review or backtesting.   |

✔ Aligns with expectations from:

- **MiFID II (EU):** Transparent algorithmic decision-making
- **FINRA (US):** Supervisory control systems with audit trail
- **SEC Guidance:** Risk surveillance systems for broker-dealers

---

## 🧠 2. Explainability & Transparency

To satisfy model risk governance:

- **SHAP + LIME Hybrid Framework** gives both global and local feature importance.
- **Per-anomaly explanations** allow human-understandable decisions.
- **Top-contributing features** and attribution scores are available on-demand.

✔ Explainability results are regulator-friendly and human-readable.

---

## 🔒 3. Privacy & Data Security

While the system uses **public market data**, the design anticipates future private datasets. Therefore:

| Concern                 | Safeguard                                                        |
|-------------------------|------------------------------------------------------------------|
| **PII / GDPR Readiness**| No personal data is processed.                                  |
| **Secure Logging**      | Logs are local, structured, and suitable for encryption.         |
| **Data Anonymisation**  | Built-in support for anonymising future feature sets if needed.  |

---

## ⚠️ 4. Bias & Fairness Considerations

While bias is minimal in price-volume market data, this project:

- **Does not hardcode thresholds or rules** based on specific assets.
- Uses **adaptive thresholds** learned from historical behaviour.
- Ensures **risk scoring is consistent across assets** via normalisation.

This reduces the chance of unfair overflagging on volatile or low-volume stocks.

---

## 📁 Regulatory Artifacts

| File Location                    | Description                                      |
|----------------------------------|--------------------------------------------------|
| `logs/explanations/*.json`       | SHAP-LIME explanations per anomaly              |
| `data/explanation_metrics.csv`   | Fidelity, sparsity, and consistency metrics     |
| `scripts/stream_data.py`         | Real-time anomaly detection with log exports    |
| `docs/user_guide.md`             | Explains system usage & interpretation          |

---

## 📌 Future Improvements

- ✳ Export to regulator-friendly **PDF summary reports** per day/week
- ✳ Add support for **regulatory-specific data schemas (e.g. XBRL)**
- ✳ Interface with trade surveillance tools or SIEM platforms

