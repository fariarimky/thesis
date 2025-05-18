# dataset.py
import os
import torch
from torch.utils.data import Dataset

class MelDataset(Dataset):
    def __init__(self, clean_dir, noisy_dir, fixed_length=None):
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.fixed_length = fixed_length
        # List .pt files in directories
        noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith('.pt')])
        clean_files = sorted([f for f in os.listdir(clean_dir) if f.endswith('.pt')])
        # Use the intersection of filenames present in both directories
        common_files = sorted(list(set(noisy_files) & set(clean_files)))
        if not common_files:
            raise RuntimeError("No common .pt files found in both clean and noisy directories.")
        if len(common_files) < len(noisy_files) or len(common_files) < len(clean_files):
            print("Warning: Some files are missing in one of the directories. Using intersection set only.")
        self.file_list = common_files

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        noisy_path = os.path.join(self.noisy_dir, file_name)
        clean_path = os.path.join(self.clean_dir, file_name)
        # Load mel spectrogram tensors (shape [1, 80, T])
        noisy_mel = torch.load(noisy_path).to(torch.float32)
        clean_mel = torch.load(clean_path).to(torch.float32)
        # Pad or truncate to fixed length if specified
        if self.fixed_length is not None:
            T = noisy_mel.shape[-1]
            if T < self.fixed_length:
                pad_length = self.fixed_length - T
                noisy_mel = torch.nn.functional.pad(noisy_mel, (0, pad_length))
                clean_mel = torch.nn.functional.pad(clean_mel, (0, pad_length))
            elif T > self.fixed_length:
                noisy_mel = noisy_mel[..., :self.fixed_length]
                clean_mel = clean_mel[..., :self.fixed_length]
        return noisy_mel, clean_mel

