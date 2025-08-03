import pandas as pd
import os
from tqdm import tqdm

# === Paths ===
eval_path = "/home/users0/haquefa/data/evaluation_results_1.csv"
output_path = "/home/users0/haquefa/data/evaluation_results_extended_1.csv"

# 3-sec metadata
cv_3sec_meta_path = "/home/users0/haquefa/data/cv/3sec/metadata/test_metadata.csv"
ls_3sec_meta_path = "/home/users0/haquefa/data/LibriSpeech/3sec/metadata/test_metadata.csv"

# ESC-50 metadata
esc50_meta_path = "/home/users0/haquefa/data/ESC-50-master/meta/esc50.csv"

# === Load CSVs ===
eval_df = pd.read_csv(eval_path)
cv3 = pd.read_csv(cv_3sec_meta_path)
ls3 = pd.read_csv(ls_3sec_meta_path)

esc50 = pd.read_csv(esc50_meta_path)

# === ESC-50 lookup by filename ===
esc50_lookup = dict(zip(esc50["filename"], esc50["category"]))

# === Helper: get snr/category ===
def get_info(row):
    fname = row["filename"]
    set_type = row["Set"]

    if set_type == "CV_3sec":
        match = cv3[cv3["noisy_path"].str.contains(fname)]
        if not match.empty:
            noise_file = os.path.basename(match.iloc[0]["noise_file"])
            category = esc50_lookup.get(noise_file, "Unknown")
            return match.iloc[0]["snr"], category

    elif set_type == "LS_3sec":
        match = ls3[ls3["noisy_path"].str.contains(fname)]
        if not match.empty:
            noise_file = os.path.basename(match.iloc[0]["noise_file"])
            category = esc50_lookup.get(noise_file, "Unknown")
            return match.iloc[0]["snr"], category

    return None, None

# === Enable tqdm for pandas apply ===
tqdm.pandas(desc="Processing evaluation rows")

# === Add columns with progress ===
eval_df[["original_snr", "esc50_category"]] = eval_df.progress_apply(lambda row: pd.Series(get_info(row)), axis=1)

# === Save ===
eval_df.to_csv(output_path, index=False)
print(f"\nExtended evaluation saved to: {output_path}")
