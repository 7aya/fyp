import os
import pandas as pd
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# === Load scores ===
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(BASE_DIR, "data", "model_scores.csv"))

# === Reshape for stats ===
df_melted = df.melt(id_vars="Model", var_name="Metric", value_name="Score")

# === Group by model ===
dense = df[df["Model"] == "Dense"]
lstm = df[df["Model"] == "LSTM"]
ens = df[df["Model"] == "Ensemble"]

# === Run paired tests only if ≥2 rows ===
comparisons = {
    "Dense vs LSTM": (dense, lstm),
    "Dense vs Ensemble": (dense, ens),
    "LSTM vs Ensemble": (lstm, ens),
}

for name, (df1, df2) in comparisons.items():
    print(f"\n📊 Comparing {name}")
    results = {}

    if len(df1) < 2 or len(df2) < 2:
        print("⚠️ Skipped — not enough samples (need ≥2 rows per model)")
        continue

    for metric in ["Precision", "Recall", "F1"]:
        try:
            stat_t, p_t = ttest_rel(df1[metric], df2[metric])
            stat_w, p_w = wilcoxon(df1[metric], df2[metric])
            results[metric] = {"t-test p": round(p_t, 4), "wilcoxon p": round(p_w, 4)}
        except Exception as e:
            results[metric] = {"t-test p": "ERR", "wilcoxon p": "ERR"}
            print(f"⚠️ {metric} test error: {e}")

    results_df = pd.DataFrame(results).T
    print(results_df)

# === Boxplot for F1 ===
sns.set(style="whitegrid")
plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x="Model", y="F1", palette="Set2")
plt.title("F1 Score Comparison")
plt.ylabel("F1 Score")
plt.tight_layout()

# === Save plot ===
OUTPUT_PLOT = os.path.join(BASE_DIR, "data", "model_f1_comparison.png")
plt.savefig(OUTPUT_PLOT)

# Safe show
try:
    plt.show()
except Exception:
    pass
