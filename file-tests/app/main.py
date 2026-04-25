import argparse
import json

import librosa
import numpy as np
import os

def load_mp3_to_mono_wav_array(mp3_path, sr=22050):
    if not os.path.exists(mp3_path):
        print(f"Error: File not found at {mp3_path}")
        return None, None

    try:
        y, loaded_sr = librosa.load(mp3_path, sr=sr, mono=True)
        return y, loaded_sr
    except Exception as e:
        print(f"Error processing {mp3_path}: {e}")
        return None, None


def main(input_dir, output_dir):
    if not os.path.exists(input_dir):
        print(f"Input directory not found: {input_dir}. Please ensure it exists and is mounted correctly.")
        exit(1)

    os.makedirs(output_dir, exist_ok=True)

    results = []

    for filename in os.listdir(input_dir):
        if filename.endswith(".mp3"):
            input_filepath = os.path.join(input_dir, filename)
            print(f"\nProcessing '{input_filepath}'...")

            audio_series, sr = load_mp3_to_mono_wav_array(input_filepath, sr=22050)

            if audio_series is not None:
                duration = len(audio_series) / sr
                print(f"Audio loaded. Sample Rate: {sr} Hz, Duration: {duration:.2f} seconds")
                results.append({"file": filename, "sample_rate": sr, "duration_seconds": round(duration, 2)})
            else:
                print("Failed to load audio.")
                results.append({"file": filename, "error": "failed to load"})

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary written to {summary_path}")


# Example Usage:
if __name__ == "__main__":

    parser = argparse.ArgumentParser("file options test script")

    parser.add_argument("--input_dir", type=str, default="./input",
                        help="Directory containing input MP3 files. Defaults to ./input.")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Directory to save processed MP3 files and summary. Defaults to ./output.")
    
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    main(input_dir, output_dir)
    
