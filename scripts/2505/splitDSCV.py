#!/usr/bin/env python3
import os
import shutil
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ======= CONFIG =======
CLEAN_DIR = "/home/users0/haquefa/data/cv/clean_voice"
NOISY_DIR = "/home/users0/haquefa/data/cv/noisy_voice"
MEL_DIR = "/home/users0/haquefa/data/cv/mel_pairs"
OUTPUT_ROOT = "/home/users0/haquefa/data/cv/split"
TRAIN_RATIO = 0.9
MAX_WORKERS = 32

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

# ======= GET MEL PAIR COUNT FOR SPLIT SIZE =======
mel_basenames = sorted([f[:-3] for f in os.listdir(MEL_DIR) if f.endswith(".pt")])
total_mel_count = len(mel_basenames)
test_count = int(total_mel_count * (1 - TRAIN_RATIO))

# ======= GET COMMON BASE FILENAMES FOR TEST =======
all_clean = set(f[:-4] for f in os.listdir(CLEAN_DIR) if f.endswith(".wav"))
all_noisy = set(f[:-4] for f in os.listdir(NOISY_DIR) if f.endswith(".wav"))
all_mel = set(f[:-3] for f in os.listdir(MEL_DIR) if f.endswith(".pt"))

# Candidates with all 3 files
candidates = sorted([b for b in all_clean if b in all_noisy and b in all_mel])
random.shuffle(candidates)
test_set = candidates[:test_count]
train_set = [b for b in mel_basenames if b not in test_set]

# ======= MOVE UTILITIES =======
def move_file(src, dst):
    if os.path.exists(src):
        shutil.move(src, dst)


# ======= MOVE IN PARALLEL =======
def move_one(bname, split):
    move_file(os.path.join(CLEAN_DIR, f"{bname}.wav"), DEST[split]["clean"])
    move_file(os.path.join(NOISY_DIR, f"{bname}.wav"), DEST[split]["noisy"])
    move_file(os.path.join(MEL_DIR, f"{bname}.pt"), DEST[split]["mel"])


def move_group(basenames, split):
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(move_one, b, split) for b in basenames]
        for _ in tqdm(as_completed(futures), total=len(futures), desc=f"Moving {split}"):
            pass

move_group(train_set, "train")
move_group(test_set, "test")

print(f"✅ Done. Total MEL: {total_mel_count}, Test set: {len(test_set)}, Train set: {len(train_set)}")
