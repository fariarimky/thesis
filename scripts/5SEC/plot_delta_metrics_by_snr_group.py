import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# === CONFIG ===
CSV_PATH = "/home/users0/haquefa/data/evaluation_results_merged.csv"
SAVE_DIR = "/home/users0/haquefa/nandu/thesis/image/0208/snr_group_plots_all_sets"
os.makedirs(SAVE_DIR, exist_ok=True)

# === Load CSV ===
df = pd.read_csv(CSV_PATH)

# === Define SNR bins ===
snr_min = int(np.floor(df["original_snr"].min()))
snr_max = int(np.ceil(df["original_snr"].max()))
snr_bins = list(range(snr_min, snr_max + 1))
snr_labels = [f"[{i},{i+1})" for i in snr_bins[:-1]]
df["snr_group"] = pd.cut(df["original_snr"], bins=snr_bins, labels=snr_labels, right=False)

# === Process per set ===
sets = df["Set"].unique()
for s in sets:
    subset = df[df["Set"] == s].copy()

    # Apply filter only to split sets
    if "split" in s.lower():
        subset = subset[(subset["original_snr"] >= 5) & (subset["original_snr"] < 15)]

    # Skip if too few data
    if subset.empty:
        continue

    # === Plot Δ PESQ and Δ STOI ===
    for metric in ["Delta_PESQ", "Delta_STOI"]:
        stats = subset.groupby("snr_group")[metric].agg(["mean", "std"]).reindex(snr_labels)

        plt.figure(figsize=(12, 5))
        plt.bar(stats.index, stats["mean"], yerr=stats["std"], capsize=4,
                color="skyblue" if metric == "Delta_PESQ" else "orange", alpha=0.85)
        plt.title(f"{metric} per 1 dB SNR Interval ({s})")
        plt.ylabel(f"{metric} (Enhanced - Noisy)")
        plt.xlabel("SNR Group (dB)")
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        fname = f"{metric.lower()}_{s.lower()}_delta_1db.png".replace(" ", "_")
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

    # === Plot Noisy vs Enhanced PESQ / STOI ===
    for metric in ["PESQ", "STOI"]:
        grouped = subset.groupby("snr_group")[[f"{metric}_Noisy", f"{metric}_Enhanced"]].mean().reindex(snr_labels)
        x = np.arange(len(snr_labels))
        width = 0.35

        plt.figure(figsize=(12, 5))
        plt.bar(x - width/2, grouped[f"{metric}_Noisy"], width, label="Noisy", alpha=0.7)
        plt.bar(x + width/2, grouped[f"{metric}_Enhanced"], width, label="Enhanced", alpha=0.85)

        plt.xticks(x, snr_labels, rotation=45)
        plt.xlabel("SNR Group (dB)")
        plt.ylabel(metric)
        plt.title(f"{metric}: Noisy vs. Enhanced per 1 dB SNR Interval ({s})")
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.legend()
        plt.tight_layout()
        fname = f"{metric.lower()}_{s.lower()}_grouped_1db.png".replace(" ", "_")
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

print(f"✅ Plots saved in: {SAVE_DIR}")
