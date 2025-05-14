import torch
import os

clean_dir = "/home/users0/haquefa/data/cv/mel/clean" # Replace with your actual path
clean_files = [os.path.join(clean_dir, f) for f in os.listdir(clean_dir) if f.endswith(".pt")]

if clean_files:
    for i in range(min(50, len(clean_files))): # Inspect a few files
        file_path = clean_files[i]
        mel_spec = torch.load(file_path)
        min_val = mel_spec.min().item()
        max_val = mel_spec.max().item()
        print(f"File: {os.path.basename(file_path)}, Min Value: {min_val:.4f}, Max Value: {max_val:.4f}")
else:
    print("No clean Mel spectrogram files found.")