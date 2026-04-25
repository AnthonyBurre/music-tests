import argparse
import librosa
import librosa.display
import matplotlib.pyplot as plt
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


def create_spectrogram(audio_time_series, sr, n_fft=2048, hop_length=512, type='magnitude', window='hann'):
    """
    Creates a spectrogram (magnitude or Mel) from an audio time 
series.

    Args:
        audio_time_series (np.ndarray): The audio time series.
        sr (int): Sample rate of the audio.
        n_fft (int): FFT window size. Defaults to 2048.
        hop_length (int): Number of samples between successive frames. Defaults to 512.
        type (str): Type of spectrogram ('magnitude', 'power', or 'mel').
                    'magnitude' for |STFT|, 'power' for |STFT|^2, 'mel' for Mel spectrogram.
        window (str): Windowing function for FFT (e.g., 'hann', 'hamm', 'blackman').

    Returns:
        np.ndarray: The spectrogram.
        np.ndarray: Frequencies (for non-Mel spectrograms).
    """
    if audio_time_series is None or sr is None:
        return None, None

    if type == 'magnitude' or type == 'power':
        # Compute the Short-Time Fourier Transform (STFT)
        stft = librosa.stft(y=audio_time_series, n_fft=n_fft, hop_length=hop_length, window=window)
        
        # Compute magnitude or power spectrogram
        if type == 'magnitude':
            spectrogram = np.abs(stft)
        else: # type == 'power'
            spectrogram = np.abs(stft)**2

        # Get frequencies for plotting
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        return spectrogram, freqs

    elif type == 'mel':
        # Compute Mel spectrogram
        # It's common to compute a power spectrogram first, then convert to Mel
        # librosa.feature.melspectrogram does this internally
        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio_time_series,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            power=2.0 # Compute power spectrogram before Mel filters
        )
        # Convert to decibels for better visualization and common ML practice
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
        return mel_spectrogram_db, None # Mel spectrograms don't have a direct linear frequency axis for plotting

    else:
        raise ValueError("Invalid spectrogram type. Choose 'magnitude', 'power', or 'mel'.")


def plot_spectrogram(spectrogram, sr, hop_length, title="Spectrogram", type='magnitude', save_path=None, figsize=(10, 5)):
    """
    Plots and optionally saves a spectrogram.

    Args:
        spectrogram (np.ndarray): The spectrogram to plot.
        sr (int): Sample rate of the audio.
        hop_length (int): Hop length used to create the spectrogram.
        title (str): Title for the plot.
        type (str): Type of spectrogram ('magnitude', 'power', or 'mel') for correct y-axis.
        save_path (str, optional): Path to save the plot image (e.g., 'spectrogram.png').
                                   If None, the plot is displayed.
        figsize (tuple): Figure size for the plot.
    """
    if spectrogram is None:
        print("No spectrogram data to plot.")
        return

    plt.figure(figsize=figsize)
    librosa.display.specshow(
        spectrogram,
        sr=sr,
        x_axis='time',
        y_axis='mel' if type == 'mel' else ('log' if type == 'power' else 'hz'), # 'log' for power, 'hz' for magnitude
        hop_length=hop_length,
        cmap='viridis' # Good colormap for spectrograms
    )
    plt.colorbar(format='%+2.0f dB' if type == 'mel' else None) # dB for Mel, otherwise default
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        plt.close() # Close the plot to free memory
        print(f"Spectrogram saved to {save_path}")
    else:
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate spectrograms from an MP3 file.")
    parser.add_argument("input", nargs="?", default="test_audio.mp3", help="Path to input MP3 file.")
    parser.add_argument("--output_dir", default=".", help="Directory to save output PNGs. Defaults to current directory.")
    args = parser.parse_args()

    input_mp3_file = args.input
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_mp3_file):
        print(f"'{input_mp3_file}' not found.")
        exit(1)

    print(f"\nProcessing '{input_mp3_file}'...")
    audio_series, sr = load_mp3_to_mono_wav_array(input_mp3_file, sr=22050)

    if audio_series is None:
        print("Failed to load audio. Cannot generate spectrograms.")
        exit(1)

    print(f"Audio loaded. Sample Rate: {sr} Hz, Duration: {len(audio_series)/sr:.2f} seconds")

    stem = os.path.splitext(os.path.basename(input_mp3_file))[0]

    magnitude_spec, _ = create_spectrogram(audio_series, sr, type='magnitude')
    if magnitude_spec is not None:
        print("Magnitude Spectrogram created. Shape:", magnitude_spec.shape)
        plot_spectrogram(magnitude_spec, sr, hop_length=512,
                         title=f"Magnitude Spectrogram of {os.path.basename(input_mp3_file)}",
                         type='magnitude',
                         save_path=os.path.join(output_dir, f"{stem}_magnitude.png"))

    mel_spec_db, _ = create_spectrogram(audio_series, sr, type='mel')
    if mel_spec_db is not None:
        print("Mel Spectrogram created. Shape:", mel_spec_db.shape)
        plot_spectrogram(mel_spec_db, sr, hop_length=512,
                         title=f"Mel Spectrogram (dB) of {os.path.basename(input_mp3_file)}",
                         type='mel',
                         save_path=os.path.join(output_dir, f"{stem}_mel.png"),
                         figsize=(12, 6))
