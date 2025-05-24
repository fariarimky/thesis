import os
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

DEBUG = True
def debug_print(*args):
    if DEBUG:
        print(*args)

class CombinedMelDataset(Dataset):
    def __init__(self, combined_dir, fixed_length=188):
        debug_print(f"[Dataset] Initializing from directory: {combined_dir}")
        self.combined_dir = combined_dir
        self.fixed_length = fixed_length
        self.file_chunks = []
        self.index_map = []

        # Build index of all chunks across all files
        for fname in sorted(os.listdir(combined_dir)):
            if fname.endswith('.pt'):
                file_path = os.path.join(combined_dir, fname)
                try:
                    data = torch.load(file_path)
                    num_chunks = data["clean_mel"].shape[0]
                    self.file_chunks.append((fname, num_chunks))
                    for c_idx in range(num_chunks):
                        self.index_map.append((fname, c_idx))
                    debug_print(f"[Dataset] Loaded {fname} with {num_chunks} chunks")
                except Exception as e:
                    debug_print(f"[Dataset] Failed to load {file_path}: {e}")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        fname, c_idx = self.index_map[idx]
        file_path = os.path.join(self.combined_dir, fname)
        data = torch.load(file_path)

        # Extract both mels from the same file
        clean_mel = data["clean_mel"][c_idx].float().unsqueeze(0)  # [1, 80, 188]
        noisy_mel = data["noisy_mel"][c_idx].float().unsqueeze(0)

        # Normalize using preprocessCV parameters
        clean_mel = (clean_mel + 80.0) / 105.0
        noisy_mel = (noisy_mel + 80.0) / 105.0

        # Handle variable lengths (though your data shows consistent 188)
        if self.fixed_length and (clean_mel.shape[-1] != self.fixed_length):
            clean_mel = self._adjust_length(clean_mel)
            noisy_mel = self._adjust_length(noisy_mel)

        return noisy_mel, clean_mel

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