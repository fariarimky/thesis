import os
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def create_symlink(src_path, dst_path):
    try:
        if os.path.exists(src_path) and not os.path.exists(dst_path):
            os.symlink(src_path, dst_path)
    except Exception as e:
        print(f"Failed to create symlink for {src_path} → {dst_path}: {e}")


def create_symlinks_parallel(src_dir, dst_dir, file_list, max_workers=32):
    os.makedirs(dst_dir, exist_ok=True)
    tasks = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for file_name in file_list:
            src_path = os.path.join(src_dir, file_name)
            dst_path = os.path.join(dst_dir, file_name)
            tasks.append(executor.submit(create_symlink, src_path, dst_path))

        for future in as_completed(tasks):
            _ = future.result()  # collect exceptions if any


def main():
    random.seed(42)
    base_data_dir = "/home/users0/haquefa/data/LibriSpeech/wav"
    link_base_dir = "/home/users0/haquefa/data/LibriSpeech/links"

    clean_dir = os.path.join(base_data_dir, "clean")
    noisy_dir = os.path.join(base_data_dir, "noisy")

    all_files = [f for f in os.listdir(clean_dir) if f.endswith(".wav")]
    random.shuffle(all_files)

    test_ratio = 0.1
    split_index = int(len(all_files) * (1 - test_ratio))
    train_files = all_files[:split_index]
    test_files = all_files[split_index:]

    # Clean
    create_symlinks_parallel(clean_dir, os.path.join(link_base_dir, "train/clean"), train_files)
    create_symlinks_parallel(clean_dir, os.path.join(link_base_dir, "test/clean"), test_files)

    # Noisy
    create_symlinks_parallel(noisy_dir, os.path.join(link_base_dir, "train/noisy"), train_files)
    create_symlinks_parallel(noisy_dir, os.path.join(link_base_dir, "test/noisy"), test_files)

    print(f"Symlinks created: {len(train_files)} train, {len(test_files)} test")


if __name__ == "__main__":
    main()
