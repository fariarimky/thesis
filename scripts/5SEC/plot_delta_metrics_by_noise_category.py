import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# === CONFIG ===
CSV_PATH = "/home/users0/haquefa/data/evaluation_results_merged.csv"
SAVE_DIR = "/home/users0/haquefa/nandu/thesis/image/0208/snr_group_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

# === Load CSV ===
df = pd.read_csv(CSV_PATH)

# === Filter [5,15) SNR only for 3sec sets ===
df["set_type"] = df["Set"].apply(lambda x: "3sec" if "3sec" in x else "5sec")
df_filtered = df[~((df["set_type"] == "3sec") &
                   ((df["original_snr"] < 5) | (df["original_snr"] >= 15)))].copy()

# === Prepare category list and sets ===
noise_categories = sorted(df["esc50_category"].dropna().unique())
sets = df["Set"].unique()

for metric in ["PESQ", "STOI"]:
    delta_metric = f"Delta_{metric}"

    for s in sets:
        subset = df_filtered[df_filtered["Set"] == s]

        if subset.empty:
            continue

        # === Compute stats ===
        delta_stats = subset.groupby("esc50_category")[delta_metric].agg(["mean", "std"]).reindex(noise_categories)
        grouped = subset.groupby("esc50_category")[[f"{metric}_Noisy", f"{metric}_Enhanced"]].mean().reindex(noise_categories)
        x = np.arange(len(noise_categories))
        width = 0.35

        # === Plot vertically stacked subplots ===
        fig, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

        # Top: Δ Metric
        axs[0].bar(x, delta_stats["mean"], yerr=delta_stats["std"], capsize=4,
                   color="skyblue" if metric == "PESQ" else "orange", alpha=0.85)
        axs[0].set_ylabel(f"Δ {metric} (Enhanced - Noisy)")
        axs[0].set_title(f"Δ {metric} by ESC-50 Noise Category ({s})")
        axs[0].grid(axis='y', linestyle='--', alpha=0.5)

        # Bottom: Noisy vs Enhanced
        axs[1].bar(x - width/2, grouped[f"{metric}_Noisy"], width, label="Noisy", alpha=0.7)
        axs[1].bar(x + width/2, grouped[f"{metric}_Enhanced"], width, label="Enhanced", alpha=0.85)
        axs[1].set_ylabel(metric)
        axs[1].set_xlabel("ESC-50 Noise Category")
        axs[1].set_title(f"{metric}: Noisy vs. Enhanced by ESC-50 Category ({s})")
        axs[1].legend()
        axs[1].grid(axis='y', linestyle='--', alpha=0.5)
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(noise_categories, rotation=90)

        plt.tight_layout()
        fname = f"{metric.lower()}_{s.lower()}_combined_by_noise.png".replace(" ", "_")
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

print(f"✅ Combined plots by noise category saved in: {SAVE_DIR}/")
