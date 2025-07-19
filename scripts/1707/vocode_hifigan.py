import os
import torch
import torchaudio
import json
import numpy as np
from tqdm import tqdm
from torch import nn
from torch.nn import functional as F
from scipy.signal import get_window

# ===== CONFIG =====
ENHANCED_MEL_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/test/enhanced_mel"
OUTPUT_WAV_DIR = "/home/users0/haquefa/data/LibriSpeech/3sec/test/enhanced_wav_hifigan"
CHECKPOINT_PATH = "/mount/studenten5/projects/haquefa/faria/strauss/thesis/hifi_gan/g_02500000"  # Update this path
CONFIG_PATH = "/mount/studenten5/projects/haquefa/faria/strauss/thesis/hifi_gan/config.json"  # Update this path
TARGET_SAMPLE_RATE = 16000  # Your target sample rate
os.makedirs(OUTPUT_WAV_DIR, exist_ok=True)


# ===== HiFi-GAN MODEL =====
class ResBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size,
                                           dilation=d, padding="same"))
            for d in dilation
        ])
        self.convs2 = nn.ModuleList([
            nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size,
                                           dilation=1, padding="same"))
            for _ in dilation
        ])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = xt + x
        return x


class Generator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_kernels = len(config["resblock_kernel_sizes"])
        self.num_upsamples = len(config["upsample_rates"])

        # Initial convolution
        self.conv_pre = nn.utils.weight_norm(
            nn.Conv1d(config["num_mels"], config["upsample_initial_channel"], 7, 1, padding=3))

        # Upsampling blocks
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(
                config["upsample_rates"],
                config["upsample_kernel_sizes"]
        )):
            self.ups.append(nn.utils.weight_norm(
                nn.ConvTranspose1d(
                    config["upsample_initial_channel"] // (2 ** i),
                    config["upsample_initial_channel"] // (2 ** (i + 1)),
                    k, u, padding=(k - u) // 2
                )))

        # Residual blocks
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = config["upsample_initial_channel"] // (2 ** (i + 1))
            for j, (k, d) in enumerate(zip(
                    config["resblock_kernel_sizes"],
                    config["resblock_dilation_sizes"]
            )):
                self.resblocks.append(ResBlock1(ch, k, d))

        # Final convolution
        self.conv_post = nn.utils.weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, x):
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self):
        for layer in self.ups:
            nn.utils.remove_weight_norm(layer)
        for layer in self.resblocks:
            for c in layer.convs1:
                nn.utils.remove_weight_norm(c)
            for c in layer.convs2:
                nn.utils.remove_weight_norm(c)
        nn.utils.remove_weight_norm(self.conv_pre)
        nn.utils.remove_weight_norm(self.conv_post)


# ===== AUDIO PROCESSING =====
def dynamic_range_compression(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression(x, C=1):
    return torch.exp(x) / C


def spectral_normalize(magnitudes):
    output = dynamic_range_compression(magnitudes)
    return output


def spectral_de_normalize(magnitudes):
    output = dynamic_range_decompression(magnitudes)
    return output


def resample_waveform(waveform, orig_freq, new_freq):
    if orig_freq == new_freq:
        return waveform

    # For 22.05kHz → 16kHz conversion
    ratio = new_freq / orig_freq
    waveform = torchaudio.functional.resample(waveform, orig_freq, new_freq)
    return waveform


# ===== INFERENCE =====
def load_hifigan(checkpoint_path, config_path, device):
    with open(config_path) as f:
        config = json.load(f)

    model = Generator(config)
    state_dict = torch.load(checkpoint_path, map_location="cpu")

    # Handle both full checkpoint and generator-only files
    if "generator" in state_dict:
        model.load_state_dict(state_dict["generator"])
    else:
        model.load_state_dict(state_dict)

    model.eval()
    model.remove_weight_norm()
    return model.to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load HiFi-GAN (trained for 22.05kHz)
    hifigan = load_hifigan(CHECKPOINT_PATH, CONFIG_PATH, device)

    # Process files
    mel_files = sorted([f for f in os.listdir(ENHANCED_MEL_DIR) if f.endswith(".pt")])
    mel_files = mel_files[:10]
    print(f"Found {len(mel_files)} mel files")

    for fname in tqdm(mel_files):
        mel_path = os.path.join(ENHANCED_MEL_DIR, fname)
        out_path = os.path.join(OUTPUT_WAV_DIR, fname.replace(".pt", ".wav"))

        try:
            # Load mel (log10 scale, [80, T])
            mel = torch.load(mel_path).to(device)

            # Convert from log10 to linear scale
            mel = 10 ** (mel / 10.0) - 1e-7
            mel = torch.clamp(mel, min=1e-7)

            # Apply spectral normalization (inverse of what was done during training)
            mel = spectral_normalize(mel)

            # Add batch dimension [1, 80, T]
            mel = mel.unsqueeze(0)

            # Generate waveform at 22.05kHz
            with torch.no_grad():
                wav_22k = hifigan(mel)
                wav_22k = wav_22k.squeeze(0).cpu()

            # Resample to target sample rate (16kHz)
            wav_16k = resample_waveform(wav_22k, 22050, TARGET_SAMPLE_RATE)

            # Save WAV
            torchaudio.save(out_path, wav_16k, TARGET_SAMPLE_RATE)

        except Exception as e:
            print(f"❌ Failed to vocode {fname}: {e}")


if __name__ == "__main__":
    main()