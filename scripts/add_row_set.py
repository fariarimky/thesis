import os
import pandas as pd
from tqdm import tqdm

# === Config ===
AUDIO_DIRS = [
    "/home/users0/haquefa/data/cv/split/test/clean",
    "/home/users0/haquefa/data/cv/3sec/test/clean_voice",
    "/home/users0/haquefa/data/cv/5sec/test/clean_voice",
    "/home/users0/haquefa/data/LibriSpeech/split/test/clean",
    "/home/users0/haquefa/data/LibriSpeech/3sec/test/clean_voice",
    "/home/users0/haquefa/data/LibriSpeech/5sec/test/clean_voice"
]
DIR_TO_SET = {
    "/home/users0/haquefa/data/cv/split/test/clean": "CV_split",
    "/home/users0/haquefa/data/cv/3sec/test/clean_voice": "CV_3sec",
    "/home/users0/haquefa/data/cv/5sec/test/clean_voice": "CV_5sec",
    "/home/users0/haquefa/data/LibriSpeech/split/test/clean": "LS_split",
    "/home/users0/haquefa/data/LibriSpeech/3sec/test/clean_voice": "LS_3sec",
    "/home/users0/haquefa/data/LibriSpeech/5sec/test/clean_voice": "LS_5sec"
}

CSV_PATH_IN = "/home/users0/haquefa/data/silence_report.csv"
CSV_PATH_OUT = "/home/users0/haquefa/data/silence_report_with_set.csv"

# === Read original CSV ===
df = pd.read_csv(CSV_PATH_IN)

# === Create set column with progress monitoring ===
set_column = []
row_index = 0

print("🔄 Assigning set labels to CSV rows...")
for dir_path in AUDIO_DIRS:
    set_name = DIR_TO_SET[dir_path]
    num_files = len([f for f in os.listdir(dir_path) if f.endswith(".wav")])
    for _ in tqdm(range(num_files), desc=f"{set_name:8}", ncols=100):
        set_column.append(set_name)
        row_index += 1

# === Add column and save ===
df["set"] = set_column
df.to_csv(CSV_PATH_OUT, index=False)
print(f"✅ Done. Saved updated CSV with 'set' column to: {CSV_PATH_OUT}")
