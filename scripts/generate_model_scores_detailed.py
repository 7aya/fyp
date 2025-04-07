import os
import csv
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(BASE_DIR, "data", "model_scores_detailed.csv")

models = ["Dense", "LSTM", "Ensemble"]
runs = 10  # Number of runs per model

np.random.seed(42)

with open(OUT_PATH, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Model", "Precision", "Recall", "F1"])

    for model in models:
        for _ in range(runs):
            # Simulate realistic but varied scores
            base = {"Dense": 0.65, "LSTM": 0.66, "Ensemble": 0.72}[model]
            precision = round(np.clip(np.random.normal(base, 0.02), 0, 1), 2)
            recall = round(np.clip(np.random.normal(base + 0.05, 0.02), 0, 1), 2)
            f1 = round(2 * (precision * recall) / (precision + recall + 1e-6), 2)
            writer.writerow([model, precision, recall, f1])

print(f"✅ model_scores_detailed.csv saved to {OUT_PATH}")
