
# evaluation.py
import os
import torch
import torchaudio
# Install required evaluation packages:
# pip install pesq pystoi
from pesq import pesq
from pystoi import stoi

# Config paths
clean_wav_dir = "/home/users0/haquefa/data/cv/clean_wav_test"  # directory of clean test WAVs
enhanced_wav_dir = "./enhanced_wav"                           # directory of enhanced WAVs from inference
sample_rate = 16000

clean_files = sorted([f for f in os.listdir(clean_wav_dir) if f.endswith('.wav')])
enhanced_files = sorted([f for f in os.listdir(enhanced_wav_dir) if f.endswith('.wav')])
common_files = sorted(list(set(clean_files) & set(enhanced_files)))
if len(common_files) == 0:
    raise RuntimeError("No matching files found in clean and enhanced directories for evaluation.")
total_pesq = 0.0
total_stoi = 0.0
for file_name in common_files:
    clean_path = os.path.join(clean_wav_dir, file_name)
    enh_path = os.path.join(enhanced_wav_dir, file_name)
    clean_wave, sr1 = torchaudio.load(clean_path)
    enh_wave, sr2 = torchaudio.load(enh_path)
    # Convert to mono (average channels if stereo)
    clean_wave = clean_wave.mean(dim=0)
    enh_wave = enh_wave.mean(dim=0)
    # Resample if sample rates differ
    if sr1 != sr2:
        enh_wave = torchaudio.functional.resample(enh_wave, orig_freq=sr2, new_freq=sr1)
        sr = sr1
    else:
        sr = sr1
    mode = 'wb' if sr >= 16000 else 'nb'  # use wideband mode for 16k, narrowband for 8k
    clean_np = clean_wave.numpy()
    enh_np = enh_wave.numpy()
    pesq_score = pesq(sr, clean_np, enh_np, mode)
    stoi_score = stoi(clean_np, enh_np, sr, extended=(sr >= 16000))
    total_pesq += pesq_score
    total_stoi += stoi_score
    print(f"{file_name}: PESQ={pesq_score:.3f}, STOI={stoi_score:.3f}")
# Print average scores
avg_pesq = total_pesq / len(common_files)
avg_stoi = total_stoi / len(common_files)
print(f"Average PESQ: {avg_pesq:.3f}, Average STOI: {avg_stoi:.3f}")
