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

    for metric in ["PESQ", "STOI"]:
        delta_metric = f"Delta_{metric}"

        # --- Δ stats ---
        delta_stats = subset.groupby("snr_group")[delta_metric].agg(["mean", "std"])
        delta_stats = delta_stats.dropna()
        delta_labels = delta_stats.index
        x = np.arange(len(delta_labels))

        # --- Noisy vs. Enhanced stats ---
        grouped = subset.groupby("snr_group")[[f"{metric}_Noisy", f"{metric}_Enhanced"]].mean()
        grouped = grouped.loc[delta_labels]  # ensure alignment
        width = 0.35

        # === Combined vertical plot ===
        fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

        # Top: Δ metric
        axs[0].bar(x, delta_stats["mean"], yerr=delta_stats["std"],
                   capsize=4, color="skyblue" if metric == "PESQ" else "orange", alpha=0.85)
        axs[0].set_ylabel(f"Δ {metric} (Enhanced - Noisy)")
        axs[0].set_title(f"Δ {metric} per 1 dB SNR Interval ({s})")
        axs[0].grid(axis='y', linestyle='--', alpha=0.5)

        # Bottom: Noisy vs Enhanced
        axs[1].bar(x - width/2, grouped[f"{metric}_Noisy"], width, label="Noisy", alpha=0.7)
        axs[1].bar(x + width/2, grouped[f"{metric}_Enhanced"], width, label="Enhanced", alpha=0.85)
        axs[1].set_ylabel(metric)
        axs[1].set_xlabel("SNR Group (dB)")
        axs[1].set_title(f"{metric} - Noisy vs. Enhanced per 1 dB SNR Interval ({s})")
        axs[1].legend()
        axs[1].grid(axis='y', linestyle='--', alpha=0.5)
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(delta_labels, rotation=45)

        plt.tight_layout()
        fname = f"{metric.lower()}_{s.lower()}_combined_vertical_1db.png".replace(" ", "_")
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

print(f"✅ Plots saved in: {SAVE_DIR}")
