from pathlib import Path
import os
import torch
import torchaudio
import json
from tqdm import tqdm
from torch.multiprocessing import Process

from scripts.ganbased.train_ddp_enhanced_3 import extract_features
from scripts.model_enhanced import UNetGenerator
from hifi_gan.models import Generator as HiFiGenerator

# ========== CONFIG ==========
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7,8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

CHECKPOINT_PATH = "/home/users0/haquefa/thesis/models/checkpoints/0505/latest.pt"
INPUT_DIR = "/home/users0/haquefa/data/LibriSpeech/links/test/noisy"
OUTPUT_DIR = "/home/users0/haquefa/data/LibriSpeech/enhanced_wavs"
HIFIGAN_CKPT = "/home/users0/haquefa/thesis/hifi_gan/g_02500000"
HIFIGAN_CONFIG = "/home/users0/haquefa/thesis/hifi_gan/config.json"
MAX_MEL_FRAMES = 1500  # Cap length for vocoder input


# ========== HELPERS ==========
class AttrDict(dict):
    def __getattr__(self, key):
        return self[key]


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


def enhance_worker(rank, files, checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Load Generator
    model = UNetGenerator().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["generator"])
    model.eval()

    # Load Vocoder
    vocoder = load_hifigan(hifigan_ckpt, hifigan_config, device)
    vocoder.eval()

    os.makedirs(output_dir, exist_ok=True)

    for fname in tqdm(files, desc=f"[GPU {rank}]"):
        try:
            wav_path = os.path.join(input_dir, fname)
            waveform, sr = torchaudio.load(wav_path)
            assert sr == 16000, f"Sample rate {sr} != 16000"

            with torch.no_grad():
                # Feature extraction
                mel = extract_features(waveform, device)  # [1, 80, T]
                mel_input = mel.unsqueeze(0)  # [1, 1, 80, T]

                # Generator forward
                enhanced = model(mel_input).squeeze(0).squeeze(0)  # [80, T']

                # Clamp and limit length
                enhanced = torch.clamp(enhanced, min=-10, max=10)
                if enhanced.shape[-1] > MAX_MEL_FRAMES:
                    print(f"[GPU {rank}] Skipping {fname} — mel too long (T={enhanced.shape[-1]})")
                    continue

                # Prepare vocoder input
                vocoder_input = enhanced.unsqueeze(0)  # [1, 80, T]
                if hasattr(vocoder, 'conv_pre'):
                    weight_shape = vocoder.conv_pre.weight.shape
                    if len(weight_shape) == 3 and weight_shape[1] != 80:
                        vocoder_input = vocoder_input.transpose(1, 2)  # [1, T, 80]

                # Clean memory and vocode
                torch.cuda.empty_cache()
                with torch.cuda.amp.autocast():
                    wav = vocoder(vocoder_input)

                wav = wav.squeeze()
                if wav.dim() > 1:
                    wav = wav.mean(dim=0)
                wav = wav / (wav.abs().max() + 1e-7)

                torchaudio.save(
                    os.path.join(output_dir, fname),
                    wav.unsqueeze(0).cpu(),
                    16000,
                    format="wav"
                )

        except Exception as e:
            print(f"\n[GPU {rank}] Error processing {fname}: {str(e)}")
            import traceback
            traceback.print_exc()


def parallel_inference(checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config):
    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".wav")])
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPUs for processing {len(files)} files")

    chunks = [files[i::num_gpus] for i in range(num_gpus)]  # Balanced distribution

    processes = []
    for rank in range(num_gpus):
        p = Process(
            target=enhance_worker,
            args=(rank, chunks[rank], checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config)
        )
        p.start()
        processes.append(p)

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("\nInterrupted. Terminating processes...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.join()
        raise


if __name__ == "__main__":
    print("Starting parallel inference...")
    parallel_inference(
        checkpoint_path=CHECKPOINT_PATH,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        hifigan_ckpt=HIFIGAN_CKPT,
        hifigan_config=HIFIGAN_CONFIG
    )
    print("Inference completed!")
