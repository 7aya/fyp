from sklearn.metrics import precision_score, recall_score, f1_score

def evaluate_anomalies(y_true, y_pred):
    """
    Evaluates anomaly detection performance using Precision, Recall, and F1-score.
    """
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    return precision, recall, f1

if __name__ == "__main__":
    import numpy as np
    # Simulated example (1 = anomaly, 0 = normal)
    # Actual anomalies
    y_true = np.random.choice([0, 1], size=100)
    # Model predictions
    y_pred = np.random.choice([0, 1], size=100)

    evaluate_anomalies(y_true, y_pred)
