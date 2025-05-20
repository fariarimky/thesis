#!/usr/bin/env python3

import pandas as pd

# Target columns
COLUMNS = [
    "sample_rate",
    "channels",
    "duration_sec",
    "max_amplitude",
    "min_amplitude",
    "mean_amplitude",
    "std_amplitude"
]

def summarize_selected_columns(csv_path):
    """Summarizes selected audio stats, ensuring full column output."""
    try:
        df = pd.read_csv(csv_path)
        print(f"\n===== Summary for {csv_path} =====\n")

        # Ensure all expected columns are present
        missing = [col for col in COLUMNS if col not in df.columns]
        if missing:
            print(f"⚠️ Warning: Missing columns: {missing}")

        # Filter only available columns
        available_cols = [col for col in COLUMNS if col in df.columns]
        df_filtered = df[available_cols]

        # Force all columns to display
        with pd.option_context('display.max_columns', None):
            print(df_filtered.describe(include='all'))

    except FileNotFoundError:
        print(f"❌ File not found: {csv_path}")
    except Exception as e:
        print(f"⚠️ Error processing {csv_path}: {e}")

if __name__ == "__main__":
    summarize_selected_columns("/home/users0/haquefa/data/cv/en/audio_metadata.csv")
    summarize_selected_columns("/home/users0/haquefa/data/LibriSpeech/audio_metadata.csv")
    summarize_selected_columns("/home/users0/haquefa/data/ESC-50-master/audio_metadata.csv")
