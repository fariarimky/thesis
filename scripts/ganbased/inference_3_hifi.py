import os
import torch
import torchaudio
import json
from pathlib import Path
from tqdm import tqdm
from torch.multiprocessing import Process
from scripts.model_enhanced import UNetGenerator
from torch.nn.utils.parametrizations import weight_norm  # replaces deprecated utils.weight_norm

# Limit visible GPUs
#os.environ["CUDA_VISIBLE_DEVICES"] = "2,3,4,5,6,7,8"

# ======== HiFi-GAN loading ========
from hifi_gan.models import Generator as HiFiGenerator

class AttrDict(dict):
    def __getattr__(self, key): return self[key]

def load_hifigan(model_path, config_path, device):
    with open(config_path) as f:
        config = AttrDict(json.load(f))
    model = HiFiGenerator(config).to(device)
    state_dict = torch.load(model_path, map_location=device)
    if "generator" in state_dict:
        state_dict = state_dict["generator"]
    model.load_state_dict(state_dict)
    model.eval()
    return model

# ======== Feature extraction ========
def extract_features(waveform, device):
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.dim() == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=512, hop_length=160, n_mels=64, power=1.0
    ).to(device)
    return torch.log(mel_transform(waveform.to(device)) + 1e-7)  # [1, 64, T]

# ======== Worker for each GPU ========
def enhance_worker(rank, files, checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    model = UNetGenerator().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["generator"])
    model.eval()

    vocoder = load_hifigan(hifigan_ckpt, hifigan_config, device)

    os.makedirs(output_dir, exist_ok=True)

    for fname in tqdm(files, desc=f"[GPU {rank}]"):
        try:
            wav_path = os.path.join(input_dir, fname)
            waveform, sr = torchaudio.load(wav_path)
            assert sr == 16000

            with torch.no_grad():
                feats = extract_features(waveform, device)  # [1, 64, T]
                enhanced_feats = model(feats.unsqueeze(0))  # [1, 1, 64, T]
                enhanced_feats = enhanced_feats.squeeze(0).squeeze(0)  # [64, T]

                # Upsample to 80 mel bins if needed
                if enhanced_feats.size(0) != 80:
                    enhanced_feats = enhanced_feats.unsqueeze(0).unsqueeze(0)  # [1, 1, 64, T]
                    enhanced_feats = torch.nn.functional.interpolate(
                        enhanced_feats, size=(80, enhanced_feats.size(-1)),
                        mode='bilinear', align_corners=False
                    ).squeeze(0).squeeze(0)  # [80, T]

                # Final safety check
                if enhanced_feats.dim() != 2:
                    raise ValueError(f"Expected 2D mel input to vocoder, got {enhanced_feats.shape}")

                # Vocoding
                wav = vocoder(enhanced_feats).squeeze(0)  # [T]
                wav = wav / (wav.abs().max() + 1e-7)

            torchaudio.save(os.path.join(output_dir, fname), wav.unsqueeze(0).cpu(), 16000)

        except Exception as e:
            print(f"[GPU {rank}] Error processing {fname}: {e}")

# ======== Parallel Inference Entry Point ========
def parallel_inference(checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config):
    files = [f for f in os.listdir(input_dir) if f.endswith(".wav")]
    num_gpus = torch.cuda.device_count()
    chunk_size = len(files) // num_gpus
    chunks = [files[i * chunk_size:(i + 1) * chunk_size] for i in range(num_gpus)]
    chunks[-1].extend(files[num_gpus * chunk_size:])  # distribute leftovers to last

    processes = []
    for rank in range(num_gpus):
        p = Process(target=enhance_worker, args=(
            rank, chunks[rank], checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config
        ))
        p.start()
        processes.append(p)

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("Interrupted. Terminating all processes.")
        for p in processes:
            p.terminate()

if __name__ == "__main__":
    parallel_inference(
        checkpoint_path="/home/users0/haquefa/thesis/models/checkpoints/0305/latest.pt",
        input_dir="/home/users0/haquefa/data/cv/links/test/noisy",
        output_dir="/home/users0/haquefa/data/cv/3/hifi/enhanced_wavs",
        hifigan_ckpt="/home/users0/haquefa/thesis/hifi_gan/g_02500000",
        hifigan_config="/home/users0/haquefa/thesis/hifi_gan/config.json"
    )
