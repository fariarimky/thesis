import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# === CONFIG ===
CSV_PATH = "/home/users0/haquefa/data/evaluation_results_merged.csv"
SAVE_DIR = "/home/users0/haquefa/nandu/thesis/image/0208/"
os.makedirs(SAVE_DIR, exist_ok=True)

# === LOAD DATA ===
df = pd.read_csv(CSV_PATH)

# === GROUP AND AGGREGATE ===
summary = df.groupby("Set").agg({
    "PESQ_Noisy": ["mean", "std"],
    "PESQ_Enhanced": ["mean", "std"],
    "STOI_Noisy": ["mean", "std"],
    "STOI_Enhanced": ["mean", "std"],
    "Delta_PESQ": ["mean", "std"],
    "Delta_STOI": ["mean", "std"]
}).reset_index()

# Flatten column names
summary.columns = ["Set",
                   "PESQ_Noisy_mean", "PESQ_Noisy_std",
                   "PESQ_Enhanced_mean", "PESQ_Enhanced_std",
                   "STOI_Noisy_mean", "STOI_Noisy_std",
                   "STOI_Enhanced_mean", "STOI_Enhanced_std",
                   "Delta_PESQ_mean", "Delta_PESQ_std",
                   "Delta_STOI_mean", "Delta_STOI_std"]
custom_order = ["CV_split", "LS_split", "CV_3sec", "LS_3sec", "CV_5sec", "LS_5sec"]
summary["Set"] = pd.Categorical(summary["Set"], categories=custom_order, ordered=True)
summary = summary.sort_values("Set")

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

# === PLOT PESQ (Noisy vs Enhanced) ===
x = np.arange(len(summary["Set"]))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, summary["PESQ_Noisy_mean"], width,
        yerr=summary["PESQ_Noisy_std"], capsize=5, label='Noisy')
plt.bar(x + width/2, summary["PESQ_Enhanced_mean"], width,
        yerr=summary["PESQ_Enhanced_std"], capsize=5, label='Enhanced')

plt.ylabel("PESQ Score")
plt.title("PESQ: Noisy vs Enhanced")
plt.xticks(x, summary["Set"])
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/pesq_noisy_vs_enhanced.png", dpi=300)
plt.close()

# === PLOT STOI (Noisy vs Enhanced) ===
plt.figure(figsize=(8, 5))
plt.bar(x - width/2, summary["STOI_Noisy_mean"], width,
        yerr=summary["STOI_Noisy_std"], capsize=5, label='Noisy')
plt.bar(x + width/2, summary["STOI_Enhanced_mean"], width,
        yerr=summary["STOI_Enhanced_std"], capsize=5, label='Enhanced')

plt.ylabel("STOI Score")
plt.title("STOI: Noisy vs Enhanced")
plt.xticks(x, summary["Set"])
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/stoi_noisy_vs_enhanced.png", dpi=300)
plt.close()

print("✅ All plots saved to:", SAVE_DIR)
