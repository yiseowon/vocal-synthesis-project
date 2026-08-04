# Vocal Synthesis Project

Tools for preparing authorized Japanese singing datasets and training a
DiffSinger acoustic model on Apple Silicon.

## Pipeline

1. Validate each song and its Japanese lyric document.
2. Isolate vocals with a Mel-Band RoFormer model.
3. Generate timestamp drafts with Whisper Large V3.
4. Export phrase clips and align Japanese phonemes with Narabas.
5. Review the alignment report and train DiffSinger.

## Included tools

- `prepare_song.py`: validate a song folder and build a lyric manifest.
- `separate_vocals.py`: isolate the vocal stem.
- `transcribe_song.py`: create a Japanese timestamp draft.
- `prepare_diffsinger_dataset.py`: export DiffSinger clips and labels.
- `align_diffsinger_phonemes.py`: generate phoneme durations.
- `build_review_site.py`: build a local listening review page.
- `apply_review_decisions.py`: apply accepted review decisions.

## Requirements

- Apple Silicon Mac
- Python 3.10+
- FFmpeg
- OpenVPI DiffSinger
- A legally authorized singing dataset

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `configs/diffsinger_acoustic.example.yaml`, replace its placeholder paths,
and use it with the standard DiffSinger preprocessing and training commands.

Audio, lyrics, generated datasets, model weights, and private experiment
configuration are intentionally excluded from this repository.
