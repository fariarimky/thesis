#!/usr/bin/env python3
import os
import shutil
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ======= CONFIG =======
CLEAN_DIR = "/home/users0/haquefa/data/LibriSpeech/clean_voice"
NOISY_DIR = "/home/users0/haquefa/data/LibriSpeech/noisy_voice"
MEL_DIR = "/home/users0/haquefa/data/LibriSpeech/mel_pairs"
OUTPUT_ROOT = "/home/users0/haquefa/data/LibriSpeech/split"
TRAIN_RATIO = 0.9
MAX_WORKERS = 32  # Adjust based on your CPU

DEST = {
    "train": {
        "clean": os.path.join(OUTPUT_ROOT, "train/clean"),
        "noisy": os.path.join(OUTPUT_ROOT, "train/noisy"),
        "mel": os.path.join(OUTPUT_ROOT, "train/mel")
    },
    "test": {
        "clean": os.path.join(OUTPUT_ROOT, "test/clean"),
        "noisy": os.path.join(OUTPUT_ROOT, "test/noisy"),
        "mel": os.path.join(OUTPUT_ROOT, "test/mel")
    }
}

# ======= PREPARE DIRECTORIES =======
for split in DEST:
    for dtype, path in DEST[split].items():
        os.makedirs(path, exist_ok=True)

# ======= GET COMMON BASE FILENAMES =======
all_clean = set(os.path.basename(f) for f in os.listdir(CLEAN_DIR) if f.endswith(".wav"))
all_noisy = set(os.path.basename(f) for f in os.listdir(NOISY_DIR) if f.endswith(".wav"))
all_mel = set(os.path.basename(f) for f in os.listdir(MEL_DIR) if f.endswith(".pt"))

common_basenames = sorted([
    f[:-4] for f in all_clean
    if f in all_noisy and f.replace(".wav", ".pt") in all_mel
])

random.shuffle(common_basenames)

train_size = int(len(common_basenames) * TRAIN_RATIO)
train_set = common_basenames[:train_size]
test_set = common_basenames[train_size:]

# ======= MOVE IN PARALLEL =======
def move_one(bname, split):
    shutil.move(os.path.join(CLEAN_DIR, f"{bname}.wav"), DEST[split]["clean"])
    shutil.move(os.path.join(NOISY_DIR, f"{bname}.wav"), DEST[split]["noisy"])
    shutil.move(os.path.join(MEL_DIR, f"{bname}.pt"), DEST[split]["mel"])


def move_group(basenames, split):
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(move_one, b, split) for b in basenames]
        for _ in tqdm(as_completed(futures), total=len(futures), desc=f"Moving {split}"):
            pass

move_group(train_set, "train")
move_group(test_set, "test")

print(f"✅ Done. Train: {len(train_set)}, Test: {len(test_set)}")
