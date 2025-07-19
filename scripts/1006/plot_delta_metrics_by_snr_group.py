import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# === CONFIG ===
CSV_PATH = "/home/users0/haquefa/data/evaluation_results_extended.csv"  # change if needed
SAVE_DIR = "/home/users0/haquefa/strauss/thesis/image/snr_group_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

# === Load CSV ===
df = pd.read_csv(CSV_PATH)

# === Filter 3sec sets to [5,15) SNR only ===
df_filtered = df.copy()
df_filtered["set_type"] = df_filtered["Set"].apply(lambda x: "3sec" if "3sec" in x else "5sec")
df_filtered = df_filtered[~((df_filtered["set_type"] == "3sec") &
                            ((df_filtered["original_snr"] < 5) | (df_filtered["original_snr"] >= 15)))]

# === Define 1 dB SNR bins
snr_min = int(np.floor(df_filtered["original_snr"].min()))
snr_max = int(np.ceil(df_filtered["original_snr"].max()))
snr_bins = list(range(snr_min, snr_max + 1))
snr_labels = [f"[{i},{i+1})" for i in snr_bins[:-1]]
df_filtered["snr_group"] = pd.cut(df_filtered["original_snr"], bins=snr_bins, labels=snr_labels, right=False)

# === Metrics and sets
metrics = ["Delta_PESQ", "Delta_STOI"]
sets = df_filtered["Set"].unique()

# === Generate plots
for metric in metrics:
    for s in sets:
        subset = df_filtered[df_filtered["Set"] == s]
        group_stats = subset.groupby("snr_group")[metric].agg(["mean", "std"]).reindex(snr_labels)

        # Plot
        plt.figure(figsize=(12, 5))
        plt.bar(group_stats.index, group_stats["mean"],
                yerr=group_stats["std"], capsize=3,
                color="skyblue" if metric == "Delta_PESQ" else "orange", alpha=0.85)
        plt.title(f"{metric} per 1 dB SNR Interval ({s})")
        plt.ylabel(f"{metric} (Enhanced - Noisy)")
        plt.xlabel("SNR Group (dB)")
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()

        # Save
        fname = f"{metric.lower()}_{s.lower()}_1db_filtered.png".replace(" ", "_")
        plt.savefig(os.path.join(SAVE_DIR, fname), dpi=300)
        plt.close()

print(f"✅ 8 plots saved in: {SAVE_DIR}/")