import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# === CONFIG ===
CSV_PATH = "/home/users0/haquefa/data/evaluation_results_extended.csv"  # change if needed
SAVE_DIR = "/home/users0/haquefa/kiwi/thesis/image/snr_group_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

# === Load CSV ===
df = pd.read_csv(CSV_PATH)

# === Filter 3sec sets to [5,15) SNR only ===
df_filtered = df.copy()
df_filtered["set_type"] = df_filtered["Set"].apply(lambda x: "3sec" if "3sec" in x else "5sec")
df_filtered = df_filtered[~((df_filtered["set_type"] == "3sec") &
                            ((df_filtered["original_snr"] < 5) | (df_filtered["original_snr"] >= 15)))]

# === Group and plot by noise category ===
noise_categories = df["esc50_category"].unique()
metrics = ["Delta_PESQ", "Delta_STOI"]
sets = df["Set"].unique()

for metric in metrics:
    for s in sets:
        subset = df[df["Set"] == s]
        group_stats = subset.groupby("esc50_category")[metric].agg(["mean", "std"]).reindex(sorted(noise_categories))

        # Plot
        plt.figure(figsize=(14, 6))
        plt.bar(group_stats.index, group_stats["mean"],
                yerr=group_stats["std"], capsize=3,
                color="skyblue" if metric == "Delta_PESQ" else "orange", alpha=0.85)
        plt.title(f"{metric} by Noise Category ({s})")
        plt.ylabel(f"{metric} (Enhanced - Noisy)")
        plt.xlabel("ESC-50 Noise Category")
        plt.xticks(rotation=90)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()

        # Save
        fname = f"{metric.lower()}_{s.lower()}_by_noise.png".replace(" ", "_")
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

print(f"✅ Plots grouped by noise category saved in: {SAVE_DIR}/")
