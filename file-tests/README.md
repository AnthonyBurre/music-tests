file-tests
==========

Batch-processes all MP3s in an input directory and writes a JSON summary of each file's sample rate and duration.

Output: `output/summary.json`

```json
[
  { "file": "track.mp3", "sample_rate": 22050, "duration_seconds": 213.4 }
]
```

Usage
-----

**Docker** (recommended)

```shell
docker build -t file-tests .
docker run --rm \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  file-tests
```

Add MP3s to `./input/` before running.

**Local**

```shell
pip install -r app/requirements.txt
python app/main.py --input_dir ./input --output_dir ./output
```

Requires `ffmpeg` on your system (`brew install ffmpeg` on macOS).
