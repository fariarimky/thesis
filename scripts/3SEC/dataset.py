import os
import time

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import random

DEBUG = True
SAFE_LOAD = True  # enable try/except around torch.load
USE_SAMPLE = False  # use only 1% of files for faster debug
TIMEOUT = 10


def debug_print(*args):
    if DEBUG:
        print(*args)
def load_with_retry(file_path, max_retries=3):
    for attempt in range(max_retries):
        try:
            with open(file_path, 'rb') as f:
                return torch.load(f, map_location='cpu')
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)  # Exponential backoff

class CombinedMelDataset(Dataset):
    def __init__(self, combined_dir, fixed_length=176):
        debug_print(f"[Dataset] Initializing from directory: {combined_dir}")
        self.combined_dir = combined_dir
        self.fixed_length = fixed_length

        self.files = sorted([f for f in os.listdir(combined_dir) if f.endswith(".pt")])
        if USE_SAMPLE:
            sample_size = max(1, int(len(self.files) * 0.01))
            self.files = random.sample(self.files, sample_size)
            debug_print(f"[Dataset] Sampling {sample_size} files for debug")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        file_path = os.path.join(self.combined_dir, fname)
        try:
            data = load_with_retry(file_path)
            clean_mel = data["clean_mel"].float().unsqueeze(0)  # [1, 80, T]
            noisy_mel = data["noisy_mel"].float().unsqueeze(0)

            clean_mel = (clean_mel + 80.0) / 105.0
            noisy_mel = (noisy_mel + 80.0) / 105.0
            clean_mel = clean_mel[:, :, :self.fixed_length]
            noisy_mel = noisy_mel[:, :, :self.fixed_length]

            return noisy_mel, clean_mel
        except Exception as e:
            debug_print(f"[ERROR] Failed to access {file_path}: {e}")
            dummy = torch.zeros((1, 80, self.fixed_length))
            return dummy.clone(), dummy.clone()

def create_splits(combined_dir, val_size=0.1):
    """Split only into train and val — test set is separate."""
    debug_print(f"[Dataset] Creating train/val splits from: {combined_dir}")
    all_files = sorted([f for f in os.listdir(combined_dir) if f.endswith('.pt')])
    train_files, val_files = train_test_split(
        all_files,
        test_size=val_size,
        random_state=42
    )
    debug_print(f"[Dataset] Split into {len(train_files)} train, {len(val_files)} val")
    return train_files, val_files
