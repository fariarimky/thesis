import pandas as pd

# === File paths ===
CSV1 = "/home/users0/haquefa/data/evaluation_results_extended.csv"
CSV2 = "/home/users0/haquefa/data/evaluation_results_extended_1.csv"
OUTPUT_CSV = "/home/users0/haquefa/data/evaluation_results_merged.csv"

# === Load CSVs ===
df1 = pd.read_csv(CSV1)
df2 = pd.read_csv(CSV2)

# === Replace set labels in df1 ===
df1["Set"] = df1["Set"].replace({
    "CV_3sec": "CV_split",
    "LS_3sec": "LS_split"
})

# === Concatenate ===
merged_df = pd.concat([df1, df2], ignore_index=True)

# === Save merged CSV ===
merged_df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Merged CSV saved to: {OUTPUT_CSV}")
