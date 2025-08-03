import random

# === Paths
input_list = "/home/users0/haquefa/data/hifigan/train/train.txt"
train_out = "/home/users0/haquefa/data/hifigan/train/train_90.txt"
val_out = "/home/users0/haquefa/data/hifigan/train/val_10.txt"

# === Load and shuffle
with open(input_list, "r") as f:
    lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

random.seed(42)
random.shuffle(lines)

# === Split 90/10
split_idx = int(0.9 * len(lines))
train_lines = lines[:split_idx]
val_lines = lines[split_idx:]

# === Write output files
with open(train_out, "w") as f:
    f.write("\n".join(train_lines))
with open(val_out, "w") as f:
    f.write("\n".join(val_lines))

print(f"✅ Wrote {len(train_lines)} training lines to {train_out}")
print(f"✅ Wrote {len(val_lines)} validation lines to {val_out}")
