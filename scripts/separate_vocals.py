#!/usr/bin/env python3
"""High-quality vocal isolation with the Kim Vocal 2 Mel-Band RoFormer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.sts.models.mel_roformer import MelRoFormer, MelRoFormerConfig


MODEL = "mlx-community/mel-roformer-kim-vocal-2-mlx"
SAMPLE_RATE = 44100
CHUNK_SIZE = 352800


def load_stereo(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio.T, orig_sr=sample_rate, target_sr=SAMPLE_RATE).T
    return audio.T


def separate(audio: np.ndarray, model: MelRoFormer, overlap: int) -> np.ndarray:
    step = CHUNK_SIZE // overlap
    starts = list(range(0, max(1, audio.shape[1] - CHUNK_SIZE + 1), step))
    final_start = max(0, audio.shape[1] - CHUNK_SIZE)
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    output = np.zeros_like(audio)
    weights = np.zeros(audio.shape[1], dtype=np.float32)
    fade = CHUNK_SIZE - step

    for index, start in enumerate(starts, start=1):
        chunk = audio[:, start : start + CHUNK_SIZE]
        valid = chunk.shape[1]
        if valid < CHUNK_SIZE:
            chunk = np.pad(chunk, ((0, 0), (0, CHUNK_SIZE - valid)))
        prediction = model(mx.array(chunk[None, ...]))[0]
        mx.eval(prediction)
        prediction = np.asarray(prediction, dtype=np.float32)[:, :valid]

        window = np.ones(valid, dtype=np.float32)
        if start > 0:
            ramp = min(fade, valid)
            window[:ramp] = np.linspace(0, 1, ramp, dtype=np.float32)
        if start + valid < audio.shape[1]:
            ramp = min(fade, valid)
            window[-ramp:] = np.minimum(
                window[-ramp:], np.linspace(1, 0, ramp, dtype=np.float32)
            )
        output[:, start : start + valid] += prediction * window
        weights[start : start + valid] += window
        print(f"chunk {index}/{len(starts)}", flush=True)

    return output / np.maximum(weights, 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--overlap", type=int, default=8, choices=(2, 4, 8))
    args = parser.parse_args()

    audio = load_stereo(args.input)
    model = MelRoFormer.from_pretrained(
        MODEL, config=MelRoFormerConfig.kim_vocal_2()
    )
    model.eval()
    vocals = separate(audio, model, args.overlap)
    peak = float(np.max(np.abs(vocals)))
    output_gain = min(1.0, 0.999 / max(peak, 1e-8))
    vocals *= output_gain
    args.output.mkdir(parents=True, exist_ok=True)
    sf.write(args.output / "vocals.wav", vocals.T, SAMPLE_RATE, subtype="FLOAT")
    (args.output / "separation.json").write_text(
        json.dumps(
            {
                "model": MODEL,
                "sample_rate": SAMPLE_RATE,
                "channels": 2,
                "chunk_size": CHUNK_SIZE,
                "overlap": args.overlap,
                "output_gain": output_gain,
                "source": str(args.input.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {args.output / 'vocals.wav'}")


if __name__ == "__main__":
    main()
