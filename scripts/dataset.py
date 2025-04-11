import torch
import torchaudio
import os
from torch.utils.data import Dataset
import torchaudio.transforms as T

class SpeechDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, target_sample_rate=16000, max_length=16000 * 5):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.target_sample_rate = target_sample_rate
        self.max_length = max_length

        # Collect only noisy files assuming paired naming convention
        self.noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith(".wav")])

    def __len__(self):
        return len(self.noisy_files)

    def pad_or_truncate(self, waveform):
        length = waveform.size(1)
        if length < self.max_length:
            pad_size = self.max_length - length
            waveform = torch.nn.functional.pad(waveform, (0, pad_size))
        else:
            waveform = waveform[:, :self.max_length]
        return waveform

    def __getitem__(self, idx):
        noisy_filename = self.noisy_files[idx]
        clean_filename = noisy_filename.replace("_noisy.wav", ".wav")  # Adjust if needed

        noisy_path = os.path.join(self.noisy_dir, noisy_filename)
        clean_path = os.path.join(self.clean_dir, clean_filename)

        noisy_waveform, sr = torchaudio.load(noisy_path)
        clean_waveform, sr_clean = torchaudio.load(clean_path)

        if sr != self.target_sample_rate:
            resample = T.Resample(sr, self.target_sample_rate)
            noisy_waveform = resample(noisy_waveform)
        if sr_clean != self.target_sample_rate:
            resample = T.Resample(sr_clean, self.target_sample_rate)
            clean_waveform = resample(clean_waveform)

        # Pad or truncate to fixed length
        noisy_waveform = self.pad_or_truncate(noisy_waveform)
        clean_waveform = self.pad_or_truncate(clean_waveform)

        return noisy_waveform, clean_waveform
