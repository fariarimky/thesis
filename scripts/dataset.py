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
        self.files = [f for f in os.listdir(noisy_dir) if f.endswith('.wav')]
        #print(f"[Dataset Init] Found {len(self.files)} WAV files.")

        # Verify first few files
        for f in self.files[:5]:
            noisy_path = os.path.realpath(os.path.join(noisy_dir, f))
            #print(f"[Dataset Init] Checking file: {noisy_path}")
            if not os.path.exists(noisy_path):
                raise FileNotFoundError(f"File not found: {noisy_path}")

    def __len__(self):
        return len(self.files)

    def pad_or_truncate(self, waveform):
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        pad_size = self.max_length - waveform.size(1)
        return torch.nn.functional.pad(waveform, (0, pad_size))

    def __getitem__(self, idx):
        filename = self.files[idx]
        try:
            #print(f"[Dataset __getitem__] Loading {filename}")
            noisy_path = os.path.realpath(os.path.join(self.noisy_dir, filename))
            clean_path = os.path.realpath(os.path.join(self.clean_dir, filename))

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

            # Normalize
            noisy_max = torch.max(torch.abs(noisy_waveform))
            clean_max = torch.max(torch.abs(clean_waveform))

            noisy_waveform = noisy_waveform / (noisy_max + 1e-7)
            clean_waveform = clean_waveform / (clean_max + 1e-7)

            return noisy_waveform, clean_waveform

        except Exception as e:
            print(f"Error loading {filename}: {str(e)}")
            # Return silent audio
            return torch.zeros(1, self.max_length), torch.zeros(1, self.max_length)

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
        clean_filename = noisy_filename
        #clean_filename = noisy_filename.replace("_noisy.wav", ".wav")  # Adjust if needed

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


class PrecomputedMelDataset(torch.utils.data.Dataset):
    def __init__(self, noisy_dir, clean_dir, max_length=512):
        self.noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.endswith('.pt')])
        self.clean_dir = clean_dir
        self.noisy_dir = noisy_dir
        self.max_length = max_length

    def __len__(self):
        return len(self.noisy_files)

    @staticmethod
    def pad_or_truncate(tensor, max_length):
        # Input: [80, T] or [1, 80, T]
        if tensor.dim() == 3:
            tensor = tensor.squeeze(0)

        n_mels, length = tensor.shape
        if length > max_length:
            tensor = tensor[:, :max_length]
        elif length < max_length:
            pad_amount = max_length - length
            tensor = F.pad(tensor, (0, pad_amount), mode='constant', value=0)
        return tensor  # [80, T]

    def __getitem__(self, idx):
        noisy = torch.load(os.path.join(self.noisy_dir, self.noisy_files[idx]))  # [80, T]
        clean = torch.load(os.path.join(self.clean_dir, self.noisy_files[idx]))

        noisy = self.pad_or_truncate(noisy, self.max_length)
        clean = self.pad_or_truncate(clean, self.max_length)

        # Add channel dimension and transpose to [1, T, 80]
        return noisy.T.unsqueeze(0), clean.T.unsqueeze(0)
