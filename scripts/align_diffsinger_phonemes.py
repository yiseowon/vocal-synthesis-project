#!/usr/bin/env python3
"""Create draft DiffSinger ph_seq/ph_dur labels with the Japanese Narabas aligner."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf


PHONES = [
    "[PAD]", "[BOS]", "[EOS]", "pau", "N", "a", "b", "by", "ch", "cl", "d",
    "dy", "e", "f", "g", "gw", "gy", "h", "hy", "i", "j", "k", "kw", "ky",
    "m", "my", "n", "ny", "o", "p", "py", "r", "ry", "s", "sh", "t", "ts",
    "ty", "u", "v", "w", "y", "z",
]
PHONE_TO_ID = {phone: index for index, phone in enumerate(PHONES)}
PAD, BOS, EOS = 0, 1, 2


def edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, token in enumerate(left, start=1):
        current = [i]
        for j, other in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def ctc_decode(ids: np.ndarray) -> list[str]:
    result = []
    previous = None
    for value in ids.tolist():
        if value != previous and value not in {PAD, BOS, EOS}:
            result.append(PHONES[value])
        previous = value
    return result


def forced_align(logits: np.ndarray, target: list[str], hop_seconds: float) -> list[tuple[float, float, str]]:
    token_ids = [BOS, *(PHONE_TO_ID[phone] for phone in target), EOS]
    logits = logits - logits.max(axis=-1, keepdims=True)
    emissions = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    likelihood = np.full(len(token_ids) + 1, -np.inf, dtype=np.float32)
    likelihood[0] = 0
    path = np.zeros((len(emissions), len(token_ids) + 1), dtype=np.uint8)
    for frame, emission in enumerate(emissions):
        previous = likelihood
        likelihood = np.full_like(previous, -np.inf)
        likelihood[0] = previous[0] + emission[PAD]
        for index in range(1, len(token_ids) + 1):
            stay = previous[index] + emission[PAD]
            move = previous[index - 1] + emission[token_ids[index - 1]]
            if move >= stay:
                likelihood[index] = move
                path[frame, index] = 1
            else:
                likelihood[index] = stay
    trace = []
    frame, index = len(emissions) - 1, len(token_ids)
    while frame >= 0:
        if path[frame, index] == 1:
            index -= 1
            trace.append((frame, index))
        frame -= 1
    trace = trace[-2::-1]
    return [
        (frame * hop_seconds, next_frame * hop_seconds, PHONES[token_ids[index]])
        for (frame, index), (next_frame, _) in zip(trace, trace[1:])
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/narabas/narabas-v0.onnx"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-similarity", type=float, default=0.60)
    args = parser.parse_args()

    manifest = json.loads((args.dataset / "review_manifest.json").read_text(encoding="utf-8"))
    if args.limit:
        manifest = manifest[: args.limit]
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    model_meta = session.get_modelmeta().custom_metadata_map
    sample_rate = int(model_meta["sample_rate"])
    hop_seconds = int(model_meta["hop_length"]) / sample_rate
    rows, accepted_rows, diagnostics = [], [], []
    for index, item in enumerate(manifest, start=1):
        name = item["name"]
        target = str(item["ph_seq"]).split()
        unknown = sorted(set(target) - PHONE_TO_ID.keys())
        if unknown:
            raise ValueError(f"{name}: unsupported phones: {unknown}")
        audio, source_rate = sf.read(args.dataset / "raw" / "wavs" / f"{name}.wav", dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if source_rate != sample_rate:
            audio = librosa.resample(audio, orig_sr=source_rate, target_sr=sample_rate)
        (logits,) = session.run(["output"], {"input": audio[None, :].astype(np.float32)})
        logits = logits[0]
        aligned = forced_align(logits, target, hop_seconds)
        if len(aligned) != len(target):
            raise RuntimeError(f"{name}: aligned {len(aligned)} of {len(target)} phones")
        sequence, durations = [], []
        if aligned[0][0] > 0:
            sequence.append("SP")
            durations.append(aligned[0][0])
        for start, end, phone in aligned:
            sequence.append(phone)
            durations.append(end - start)
        audio_duration = len(audio) / sample_rate
        if audio_duration > aligned[-1][1]:
            sequence.append("SP")
            durations.append(audio_duration - aligned[-1][1])
        predicted = ctc_decode(np.argmax(logits, axis=-1))
        similarity = 1 - edit_distance(target, predicted) / max(1, len(target), len(predicted))
        rows.append({"name": name, "ph_seq": " ".join(sequence), "ph_dur": " ".join(f"{d:.6f}" for d in durations)})
        if similarity >= args.min_similarity:
            accepted_rows.append(rows[-1])
        diagnostics.append({
            "name": name,
            "ctc_phone_similarity": round(similarity, 3),
            "phones": len(target),
            "automatic_status": "pass" if similarity >= args.min_similarity else "reject",
        })
        print(f"{index}/{len(manifest)} {name}: similarity={similarity:.3f}", flush=True)

    for filename, values in (("transcriptions_draft.csv", rows), ("transcriptions.csv", accepted_rows)):
        handle = (args.dataset / "raw" / filename).open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(handle, fieldnames=["name", "ph_seq", "ph_dur"])
        writer.writeheader()
        writer.writerows(values)
        handle.close()
    (args.dataset / "alignment_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    used_phones = sorted({phone for row in accepted_rows for phone in row["ph_seq"].split()} - {"SP"})
    (args.dataset / "dictionary.txt").write_text(
        "".join(f"{phone}\t{phone}\n" for phone in used_phones), encoding="utf-8"
    )
    print(f"wrote {len(rows)} drafts; {len(accepted_rows)} passed similarity >= {args.min_similarity:.2f}")


if __name__ == "__main__":
    main()
