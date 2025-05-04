import os
import torch
import torchaudio
import torch.multiprocessing as mp
from pesq import pesq
from pystoi import stoi
from tqdm import tqdm


def compute_sisdr(est, ref):
    est = est.squeeze().numpy()
    ref = ref.squeeze().numpy()
    min_len = min(len(est), len(ref))
    est, ref = est[:min_len], ref[:min_len]
    ref_energy = (ref ** 2).sum()
    alpha = (est * ref).sum() / ref_energy
    projection = alpha * ref
    e_noise = est - projection
    sisdr = 10 * torch.log10((projection ** 2).sum() / (e_noise ** 2).sum())
    return sisdr


def evaluate_worker(rank, files, enhanced_dir, clean_dir, return_dict):
    sample_rate = 16000
    pesq_scores, stoi_scores, sisdr_scores = [], [], []

    for fname in tqdm(files, desc=f"[GPU {rank}]"):
        try:
            clean_path = os.path.join(clean_dir, fname)
            enhanced_path = os.path.join(enhanced_dir, fname)

            if not os.path.exists(clean_path) or not os.path.exists(enhanced_path):
                continue

            clean, _ = torchaudio.load(clean_path)
            enhanced, _ = torchaudio.load(enhanced_path)

            min_len = min(clean.shape[-1], enhanced.shape[-1])
            clean = clean[..., :min_len]
            enhanced = enhanced[..., :min_len]

            pesq_score = pesq(sample_rate, clean.squeeze().numpy(), enhanced.squeeze().numpy(), 'nb')
            stoi_score = stoi(clean.squeeze().numpy(), enhanced.squeeze().numpy(), sample_rate, extended=False)
            sisdr_score = compute_sisdr(enhanced, clean)

            pesq_scores.append(pesq_score)
            stoi_scores.append(stoi_score)
            sisdr_scores.append(sisdr_score)

        except Exception as e:
            print(f"[GPU {rank}] Error with {fname}: {e}")

    return_dict[rank] = {
        "pesq": pesq_scores,
        "stoi": stoi_scores,
        "sisdr": sisdr_scores
    }


def parallel_evaluate(enhanced_dir, clean_dir):
    files = [f for f in os.listdir(enhanced_dir) if f.endswith('.wav')]
    num_gpus = torch.cuda.device_count()
    chunk_size = len(files) // num_gpus
    chunks = [files[i * chunk_size:(i + 1) * chunk_size] for i in range(num_gpus)]
    if len(files) % num_gpus:
        chunks[-1].extend(files[num_gpus * chunk_size:])

    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []

    for rank in range(num_gpus):
        p = mp.Process(target=evaluate_worker, args=(rank, chunks[rank], enhanced_dir, clean_dir, return_dict))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # Aggregate
    all_pesq, all_stoi, all_sisdr = [], [], []
    for result in return_dict.values():
        all_pesq.extend(result["pesq"])
        all_stoi.extend(result["stoi"])
        all_sisdr.extend(result["sisdr"])

    print("\n✅ Parallel Evaluation Summary")
    print(f"Evaluated {len(all_pesq)} files")
    print(f"Avg PESQ:  {sum(all_pesq) / len(all_pesq):.4f}")
    print(f"Avg STOI:  {sum(all_stoi) / len(all_stoi):.4f}")
    print(f"Avg SI-SDR:{sum(all_sisdr) / len(all_sisdr):.4f}")


if __name__ == "__main__":
    parallel_evaluate(
        enhanced_dir="/home/users0/haquefa/data/cv/3/enhanced_wavs",
        clean_dir="/home/users0/haquefa/data/cv/links/test/clean"
    )
