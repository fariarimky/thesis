import os
import torch
import torchaudio
from torch.multiprocessing import Process
from tqdm import tqdm
from scripts.model_enhanced import UNetGenerator

# Use GPUs 0–8 (ensure it's consistent)
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3,4,5,6,7,8"

def extract_features(waveform, device):
    # Ensure 2D shape: [1, T]
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)  # [T] → [1, T]
    elif waveform.dim() == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # stereo → mono

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        hop_length=160,
        n_mels=64,
        power=1.0
    ).to(device)

    return torch.log(mel_transform(waveform.to(device)) + 1e-7)



def mel_to_waveform_griffin_lim(mel_spec, device):
    spec = torch.exp(mel_spec) - 1e-7
    inverse_mel = torchaudio.transforms.InverseMelScale(
        n_stft=257, n_mels=64, sample_rate=16000
    ).to(device)
    linear_spec = inverse_mel(spec)
    griffin_lim = torchaudio.transforms.GriffinLim(
        n_fft=512, hop_length=160, n_iter=32
    ).to(device)
    return griffin_lim(linear_spec)


def enhance_worker(rank, files, checkpoint_path, input_dir, output_dir):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    model = UNetGenerator().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["generator"])
    model.eval()

    os.makedirs(output_dir, exist_ok=True)

    for fname in tqdm(files, desc=f"[GPU {rank}]"):
        try:
            wav_path = os.path.join(input_dir, fname)
            waveform, sr = torchaudio.load(wav_path)
            assert sr == 16000, "Sample rate mismatch"

            with torch.no_grad():
                feats = extract_features(waveform, device)  # [1, 64, T]
                enhanced_feats = model(feats.unsqueeze(0))  # [1, 1, 64, T]
                enhanced_feats = enhanced_feats.squeeze(0).squeeze(0)  # [64, T]

                # Fix low dynamic range and clip
                enhanced_feats = torch.clamp(enhanced_feats * 10, min=-10, max=2)

                enhanced_wave = mel_to_waveform_griffin_lim(enhanced_feats, device)
                enhanced_wave = enhanced_wave / (enhanced_wave.abs().max() + 1e-7)

            torchaudio.save(os.path.join(output_dir, fname), enhanced_wave.unsqueeze(0).cpu(), 16000)
        except Exception as e:
            print(f"[GPU {rank}] Error processing {fname}: {e}")


def parallel_inference(checkpoint_path, input_dir, output_dir):
    files = [f for f in os.listdir(input_dir) if f.endswith(".wav")]
    num_gpus = torch.cuda.device_count()
    chunk_size = len(files) // num_gpus
    chunks = [files[i * chunk_size:(i + 1) * chunk_size] for i in range(num_gpus)]
    if len(files) % num_gpus:
        chunks[-1].extend(files[num_gpus * chunk_size:])

    processes = []
    for rank in range(num_gpus):
        p = Process(target=enhance_worker, args=(rank, chunks[rank], checkpoint_path, input_dir, output_dir))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

if __name__ == "__main__":
    parallel_inference(
        checkpoint_path="/home/users0/haquefa/thesis/models/checkpoints/latest.pt",
        input_dir="/home/users0/haquefa/data/cv/links/test/noisy",
        output_dir="/home/users0/haquefa/data/cv/3/enhanced_wavs"
    )
