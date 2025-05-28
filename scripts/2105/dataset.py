import os
import time

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import random

DEBUG = True
SAFE_LOAD = True  # enable try/except around torch.load
USE_SAMPLE = True  # use only 1% of files for faster debug
TIMEOUT = 10
MAX_CHUNKS_PER_FILE = 100  # Optional: limit how many chunks we index per file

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
    def __init__(self, combined_dir, fixed_length=188):
        debug_print(f"[Dataset] Initializing from directory: {combined_dir}")
        self.combined_dir = combined_dir
        self.fixed_length = fixed_length
        self.file_chunks = []
        self.index_map = []

        all_files = sorted([f for f in os.listdir(combined_dir) if f.endswith(".pt")])
        if USE_SAMPLE:
            sample_size = max(1, int(len(all_files) * 0.01))
            all_files = random.sample(all_files, sample_size)
            debug_print(f"[Dataset] Sampling {sample_size} files for debug")

        for fname in all_files:
            file_path = os.path.join(combined_dir, fname)
            try:
                data = load_with_retry(file_path)
                num_chunks = min(data["clean_mel"].shape[0], MAX_CHUNKS_PER_FILE)
                self.file_chunks.append((fname, num_chunks))
                for c_idx in range(num_chunks):
                    self.index_map.append((fname, c_idx))
                debug_print(f"[Dataset] Loaded {fname} with {num_chunks} chunks")
            except Exception as e:
                if SAFE_LOAD:
                    debug_print(f"[ERROR] Failed to load {file_path}: {e}")
                else:
                    raise

        debug_print(f"[Dataset] Total files: {len(self.file_chunks)}, Total chunks: {len(self.index_map)}")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        fname, c_idx = self.index_map[idx]
        file_path = os.path.join(self.combined_dir, fname)
        try:
            data = load_with_retry(file_path)
            clean_mel = data["clean_mel"][c_idx].float().unsqueeze(0)
            noisy_mel = data["noisy_mel"][c_idx].float().unsqueeze(0)

            clean_mel = (clean_mel + 80.0) / 105.0
            noisy_mel = (noisy_mel + 80.0) / 105.0

            if self.fixed_length and (clean_mel.shape[-1] != self.fixed_length):
                clean_mel = self._adjust_length(clean_mel)
                noisy_mel = self._adjust_length(noisy_mel)

            return noisy_mel, clean_mel

        except Exception as e:
            debug_print(f"[ERROR] Failed to access {file_path}: {e}")
            dummy = torch.zeros((1, 80, self.fixed_length))
            return dummy.clone(), dummy.clone()

    def _adjust_length(self, mel):
        """Pad or truncate to fixed length"""
        current_length = mel.shape[-1]
        if current_length < self.fixed_length:
            pad = self.fixed_length - current_length
            return torch.nn.functional.pad(mel, (0, pad))
        return mel[..., :self.fixed_length]


def create_splits(combined_dir, test_size=0.2, val_size=0.1):
    """Split at file level while preserving chunk relationships"""
    debug_print(f"[Dataset] Creating train/val/test splits from: {combined_dir}")
    all_files = sorted([f for f in os.listdir(combined_dir) if f.endswith('.pt')])
    train_files, test_val_files = train_test_split(
        all_files,
        test_size=test_size + val_size,
        random_state=42
    )
    test_files, val_files = train_test_split(
        test_val_files,
        test_size=val_size / (test_size + val_size),
        random_state=42
    )
    debug_print(f"[Dataset] Split into {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
    return train_files, val_files, test_files