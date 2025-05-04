import torch
import torchaudio
import os
from torch.utils.data import Dataset
import torchaudio.transforms as T
import torch.nn.functional as F


class WaveformDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, max_length, sample_rate=16000):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.max_length = max_length
        self.sample_rate = sample_rate
        self.files = sorted([f for f in os.listdir(noisy_dir) if f.endswith('.wav')])

        # Pre-compute global stats if needed
        self.global_max = 1.0  # Assuming data is pre-normalized

    def __len__(self):
        return len(self.files)

    def pad_or_truncate(self, waveform):
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        pad_size = self.max_length - waveform.size(1)
        return F.pad(waveform, (0, pad_size))

    def __getitem__(self, idx):
        filename = self.files[idx]
        try:
            noisy_path = os.path.join(self.noisy_dir, filename)
            clean_path = os.path.join(self.clean_dir, filename)

            noisy_waveform, sr_n = torchaudio.load(noisy_path)
            clean_waveform, sr_c = torchaudio.load(clean_path)

            # Resample if needed
            if sr_n != self.sample_rate:
                noisy_waveform = torchaudio.functional.resample(noisy_waveform, sr_n, self.sample_rate)
            if sr_c != self.sample_rate:
                clean_waveform = torchaudio.functional.resample(clean_waveform, sr_c, self.sample_rate)

            # Process waveforms
            noisy_waveform = self.pad_or_truncate(noisy_waveform)
            clean_waveform = self.pad_or_truncate(clean_waveform)

            # Normalize using global max
            noisy_waveform = noisy_waveform / self.global_max
            clean_waveform = clean_waveform / self.global_max

            return noisy_waveform, clean_waveform

        except Exception as e:
            print(f"Error loading {filename}: {str(e)}")
            return torch.zeros(1, self.max_length), torch.zeros(1, self.max_length)


class PrecomputedMelDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, max_length=512):
        self.noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith('.pt')])
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.max_length = max_length

    def __len__(self):
        return len(self.noisy_files)

    @staticmethod
    def pad_or_truncate(tensor, max_length):
        if tensor.dim() == 3:
            tensor = tensor.squeeze(0)

        n_mels, length = tensor.shape
        if length > max_length:
            tensor = tensor[:, :max_length]
        elif length < max_length:
            pad_amount = max_length - length
            tensor = F.pad(tensor, (0, pad_amount), mode='constant', value=-11.52)  # log(1e-5)
        return tensor

    def __getitem__(self, idx):
        noisy = torch.load(os.path.join(self.noisy_dir, self.noisy_files[idx]))
        clean = torch.load(os.path.join(self.clean_dir, self.noisy_files[idx]))

        noisy = self.pad_or_truncate(noisy, self.max_length)
        clean = self.pad_or_truncate(clean, self.max_length)

        return noisy.unsqueeze(0), clean.unsqueeze(0)  # [1, 80, T]