import pandas as pd
import matplotlib.pyplot as plt

# === CONFIG ===
CSV_PATH = "/home/users0/haquefa/data/evaluation_results_extended.csv"  # path to your file
SAVE_DIR = "/home/users0/haquefa/strauss/thesis/image/"  # output directory for plots

# === LOAD DATA ===
df = pd.read_csv(CSV_PATH)

# === GROUP AND AGGREGATE ===
summary = df.groupby("Set").agg({
    "Delta_PESQ": ["mean", "std"],
    "Delta_STOI": ["mean", "std"]
}).reset_index()

# Flatten column names
summary.columns = ["Set", "Delta_PESQ_mean", "Delta_PESQ_std", "Delta_STOI_mean", "Delta_STOI_std"]

# === PLOT Δ PESQ ===
plt.figure(figsize=(8, 5))
plt.bar(summary["Set"], summary["Delta_PESQ_mean"],
        yerr=summary["Delta_PESQ_std"], capsize=5, alpha=0.8)
plt.ylabel("Δ PESQ (Enhanced - Noisy)")
plt.title("Δ PESQ per Set")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/delta_pesq_per_set.png", dpi=300)
plt.close()

# === PLOT Δ STOI ===
plt.figure(figsize=(8, 5))
plt.bar(summary["Set"], summary["Delta_STOI_mean"],
        yerr=summary["Delta_STOI_std"], capsize=5, alpha=0.8, color='orange')
plt.ylabel("Δ STOI (Enhanced - Noisy)")
plt.title("Δ STOI per Set")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/delta_stoi_per_set.png", dpi=300)
plt.close()

print("✅ Plots saved in:", SAVE_DIR)
