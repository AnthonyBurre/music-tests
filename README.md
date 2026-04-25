# music-tests

Sandbox for experimenting with audio processing in Python. Two independent modules:

| Module | What it does |
|---|---|
| `spectrogram/` | Generates magnitude and Mel spectrograms from an MP3 |
| `file-tests/` | Dockerized batch processor — loads MP3s and writes a summary |

Both use [librosa](https://librosa.org) for audio loading and feature extraction.

---

## spectrogram

Reads an MP3, computes a magnitude and a Mel spectrogram, and saves both as PNGs.

**Setup**

```shell
cd spectrogram
pip install -r requirements.txt
```

Requires `ffmpeg` on your system (`brew install ffmpeg` on macOS).

**Run**

```shell
# defaults to test_audio.mp3 in the current directory
python audio_spectrogram.py

# specify a file and output directory
python audio_spectrogram.py path/to/track.mp3 --output_dir ./out
```

Outputs `<stem>_magnitude.png` and `<stem>_mel.png` in the output directory.

**Docker**

```shell
cd spectrogram
docker build -t spectrogram .
docker run --rm spectrogram
```

---

## file-tests

Batch-processes all MP3s in an input directory and writes a JSON summary of each file's sample rate and duration.

**Setup**

```shell
cd file-tests
pip install -r app/requirements.txt
```

**Run**

```shell
python app/main.py --input_dir ./input --output_dir ./output
```

Output: `output/summary.json`

```json
[
  { "file": "track.mp3", "sample_rate": 22050, "duration_seconds": 213.4 }
]
```

**Docker** (easiest — no local Python setup needed)

```shell
cd file-tests
docker build -t file-tests .
docker run --rm \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  file-tests
```

Add MP3s to `./input/` before running. Results appear in `./output/summary.json`.
