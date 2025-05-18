# inference.py
import os
import torch
import torchaudio
from model import Generator

# Configurations
noisy_input_dir = "/home/users0/haquefa/data/cv/mel/noisy"  # directory of input noisy mel .pt files
enhanced_mel_dir = "./enhanced_mel"                        # where to save enhanced mel .pt
enhanced_wav_dir = "./enhanced_wav"                        # where to save enhanced audio .wav
generator_checkpoint = "checkpoints/best_generator.pth"    # trained generator checkpoint
vocoder_checkpoint = None        # path to HiFi-GAN vocoder checkpoint (if available)
use_torchhub_vocoder = True      # use NVIDIA HiFi-GAN from torch.hub if no vocoder checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load generator
generator = Generator().to(device)
ckpt = torch.load(generator_checkpoint, map_location=device)
state_dict = ckpt["generator"] if "generator" in ckpt else ckpt
generator.load_state_dict(state_dict)
generator.eval()

# Load vocoder (HiFi-GAN)
vocoder = None
if vocoder_checkpoint is not None:
    try:
        from hifigan import Generator as HiFiGANGenerator
    except ImportError:
        HiFiGANGenerator = None
    if HiFiGANGenerator is not None:
        vocoder = HiFiGANGenerator().to(device)
        vocoder.load_state_dict(torch.load(vocoder_checkpoint, map_location=device))
        vocoder.eval()
    else:
        print("HiFi-GAN model definition not found. Skipping vocoder load.")
if vocoder is None and use_torchhub_vocoder:
    try:
        vocoder = torch.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_hifigan', verbose=False).to(device)
        vocoder.eval()
        print("Loaded NVIDIA HiFi-GAN vocoder from torch.hub.")
    except Exception as e:
        print("Torch hub HiFi-GAN load failed:", e)
        vocoder = None

# Create output directories
os.makedirs(enhanced_mel_dir, exist_ok=True)
os.makedirs(enhanced_wav_dir, exist_ok=True)

# Determine files to process
if os.path.isfile("test_files.txt"):
    with open("test_files.txt", "r") as f:
        file_list = [line.strip() for line in f if line.strip()]
else:
    file_list = [f for f in os.listdir(noisy_input_dir) if f.endswith('.pt')]

for file_name in file_list:
    noisy_path = os.path.join(noisy_input_dir, file_name)
    if not os.path.exists(noisy_path):
        continue
    # Load noisy mel spectrogram
    noisy_mel = torch.load(noisy_path).to(device)  # shape [1, 80, T]
    with torch.no_grad():
        enhanced_mel = generator(noisy_mel.unsqueeze(0))  # [1, 1, 80, T]
    enhanced_mel = enhanced_mel.squeeze(0).cpu()  # [1, 80, T] on CPU
    # Save enhanced mel spectrogram (.pt file)
    out_mel_path = os.path.join(enhanced_mel_dir, file_name)
    torch.save(enhanced_mel, out_mel_path)
    # Convert to waveform with vocoder if available
    if vocoder is not None:
        # HiFi-GAN typically expects linear-scale mel spectrogram
        mel_linear = (10.0 ** (enhanced_mel / 10.0)).to(device)  # invert dB to linear
        with torch.no_grad():
            if hasattr(vocoder, "infer"):
                audio = vocoder.infer(mel_linear)
            else:
                # Assume vocoder forward returns waveform
                audio = vocoder(mel_linear)
            # audio shape [1, N] or [N], ensure 1D tensor
            audio = audio.squeeze(0).clamp(-1, 1).cpu()
        # Resample if using torch.hub HiFi-GAN (which is 22050Hz for LJSpeech)
        target_sr = 16000
        if 'nvidia_hifigan' in str(vocoder.__class__):
            audio = torchaudio.functional.resample(audio, orig_freq=22050, new_freq=target_sr)
        # Save waveform as .wav
        out_wav_path = os.path.join(enhanced_wav_dir, file_name.replace('.pt', '.wav'))
        torchaudio.save(out_wav_path, audio.unsqueeze(0), target_sr)
        print(f"Saved enhanced WAV: {out_wav_path}")
