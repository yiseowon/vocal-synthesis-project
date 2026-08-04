#!/usr/bin/env python3
"""Align lyrics, export review clips, score them, and extract provisional features."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import wave
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import pyopenjtalk


HOP = 441


def edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, token in enumerate(left, start=1):
        current = [i]
        for j, other in enumerate(right, start=1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != other))
            )
        previous = current
    return previous[-1]


def partition_words(
    lines: list[dict[str, object]], words: list[dict[str, object]]
) -> list[tuple[int, int]]:
    """Split one Whisper segment's words between its assigned lyric lines."""
    if len(lines) == 1 or len(words) < len(lines):
        return [(0, len(words))]
    word_phones = [pyopenjtalk.g2p(str(word["word"])).split() for word in words]
    states: dict[tuple[int, int], tuple[float, list[tuple[int, int]]]] = {(0, 0): (0.0, [])}
    for line_index, line in enumerate(lines):
        next_states: dict[tuple[int, int], tuple[float, list[tuple[int, int]]]] = {}
        remaining_lines = len(lines) - line_index - 1
        for (_, used_words), (score, ranges) in states.items():
            for end in range(used_words + 1, len(words) - remaining_lines + 1):
                observed = sum(word_phones[used_words:end], [])
                expected = line["phonemes"]
                cost = edit_distance(expected, observed) / max(1, len(expected), len(observed))
                key = (line_index + 1, end)
                candidate = (score + cost, ranges + [(used_words, end)])
                if key not in next_states or candidate[0] < next_states[key][0]:
                    next_states[key] = candidate
        states = next_states
    return states[(len(lines), len(words))][1]


def snap_boundaries(items: list[dict[str, object]], audio_path: Path) -> None:
    """Snap adjacent word boundaries to the quietest 10 ms vocal frame."""
    signal, sample_rate = librosa.load(audio_path, sr=44100, mono=True)
    rms = librosa.feature.rms(y=signal, frame_length=882, hop_length=HOP, center=True)[0]

    def quietest(start: float, end: float) -> float:
        if end <= start:
            center = (start + end) / 2
            start, end = center - 0.08, center + 0.08
        first = max(0, int(start * sample_rate / HOP))
        last = min(len(rms), max(first + 1, int(end * sample_rate / HOP) + 1))
        return float((first + int(np.argmin(rms[first:last]))) * HOP / sample_rate)

    for item in items:
        item["start_seconds"] = max(0.0, item["_raw_start"] - 0.12)
        item["end_seconds"] = min(len(signal) / sample_rate, item["_raw_end"] + 0.18)
    for previous, current in zip(items, items[1:]):
        gap = current["_raw_start"] - previous["_raw_end"]
        if gap <= 0.60:
            boundary = quietest(previous["_raw_end"], current["_raw_start"])
            previous["end_seconds"] = boundary
            current["start_seconds"] = boundary
    for item in items:
        item["start_seconds"] = round(item["start_seconds"], 3)
        item["end_seconds"] = round(item["end_seconds"], 3)
        del item["_raw_start"]
        del item["_raw_end"]


def align(lyrics: list[dict[str, object]], segments: list[dict[str, object]]) -> list[dict[str, object]]:
    lyric_phones = [entry["phonemes"] for entry in lyrics]
    segment_phones = [pyopenjtalk.g2p(str(segment["text"])).split() for segment in segments]
    states: dict[int, tuple[float, list[tuple[int, int, int]]]] = {0: (0.0, [])}
    for segment_index, observed in enumerate(segment_phones):
        next_states: dict[int, tuple[float, list[tuple[int, int, int]]]] = {}
        remaining_segments = len(segments) - segment_index - 1
        for used_lines, (score, groups) in states.items():
            max_count = min(3, len(lyrics) - used_lines - remaining_segments)
            for count in range(1, max_count + 1):
                expected = sum(lyric_phones[used_lines : used_lines + count], [])
                normalised = edit_distance(expected, observed) / max(1, len(expected), len(observed))
                candidate_score = score + normalised + 0.04 * (count - 1)
                new_used = used_lines + count
                old = next_states.get(new_used)
                if old is None or candidate_score < old[0]:
                    next_states[new_used] = (
                        candidate_score,
                        groups + [(segment_index, used_lines, count)],
                    )
        states = next_states

    finished = states.get(len(lyrics))
    if finished is None:
        raise RuntimeError("Could not map every lyric line to the Whisper segments")

    result = []
    for segment_index, start_line, count in finished[1]:
        segment = segments[segment_index]
        group = lyrics[start_line : start_line + count]
        words = [word for word in segment.get("words", []) if "start" in word and "end" in word]
        ranges = partition_words(group, words)
        if len(ranges) != len(group):
            ranges = [(0, len(words)) for _ in group]
        for entry, (word_start, word_end) in zip(group, ranges):
            assigned = words[word_start:word_end]
            observed = pyopenjtalk.g2p("".join(str(word["word"]) for word in assigned)).split()
            expected = entry["phonemes"]
            confidence = 1 - edit_distance(expected, observed) / max(1, len(expected), len(observed))
            raw_start = float(assigned[0]["start"]) if assigned else float(segment["start"])
            raw_end = float(assigned[-1]["end"]) if assigned else float(segment["end"])
            result.append(
                {
                    **entry,
                    "_raw_start": raw_start,
                    "_raw_end": raw_end,
                    "asr_segment": segment_index,
                    "alignment_confidence": round(confidence, 3),
                    "timing_method": "whisper_large_v3_word_rms_alignment_v3",
                    "quality_status": "review_required",
                }
            )
    return result


def measurements(path: Path) -> tuple[float, float, float, float]:
    with wave.open(str(path), "rb") as wav:
        sample_rate, frames = wav.getframerate(), wav.getnframes()
        audio = np.frombuffer(wav.readframes(frames), dtype=np.int16).astype(np.float32) / 32768
    frame = max(1, sample_rate // 20)
    usable = audio[: len(audio) // frame * frame]
    rms = np.sqrt(np.mean(usable.reshape(-1, frame) ** 2, axis=1)) if len(usable) else np.array([0.0])
    return (
        frames / sample_rate,
        float(20 * np.log10(max(1e-8, np.mean(rms)))),
        float(np.mean(rms > 0.008)),
        float(np.max(np.abs(audio))) if len(audio) else 0.0,
    )


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work_dir", type=Path)
    args = parser.parse_args()
    root = args.work_dir
    metadata, audio = root / "metadata", root / "dataset" / "audio" / "vocals.wav"
    lyrics = json.loads((metadata / "lyrics_manifest.json").read_text(encoding="utf-8"))
    segments = json.loads((metadata / "whisper" / "vocals.json").read_text(encoding="utf-8"))["segments"]
    items = align(lyrics, segments)
    snap_boundaries(items, audio)
    write_json(metadata / "alignment_draft.json", items)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")
    candidates = root / "dataset" / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    for item in items:
        destination = candidates / f"{item['id']}.wav"
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-ss", str(item["start_seconds"]),
                "-t", str(item["end_seconds"] - item["start_seconds"]), "-i", str(audio),
                "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(destination),
            ],
            check=True,
        )
        item["audio_path"] = str(destination.relative_to(root))
        duration, rms_db, active_ratio, peak = measurements(destination)
        item.update(
            duration_seconds=round(duration, 3),
            mean_rms_db=round(rms_db, 2),
            active_ratio=round(active_ratio, 3),
            peak=round(peak, 4),
        )
        flags = []
        if item["alignment_confidence"] < 0.80:
            flags.append("low_alignment_confidence")
        if duration < 0.8 or duration > 10:
            flags.append("unusual_duration")
        if active_ratio < 0.45:
            flags.append("too_much_silence_or_leakage")
        if rms_db < -42:
            flags.append("quiet_candidate")
        item["review_flags"] = flags
        item["review_priority"] = "high" if flags else "normal"

    write_json(metadata / "training_manifest_draft.json", items)
    automatic = [item for item in items if not item["review_flags"]]
    review = [item for item in items if item["review_flags"]]
    write_json(metadata / "automatic_passes.json", automatic)
    write_json(metadata / "review_required.json", review)

    features = root / "dataset" / "features"
    features.mkdir(parents=True, exist_ok=True)
    for old_feature in features.glob("*.npz"):
        old_feature.unlink()
    for item in automatic:
        signal, sample_rate = librosa.load(root / item["audio_path"], sr=44100, mono=True)
        f0, voiced, probability = librosa.pyin(
            signal,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sample_rate,
            hop_length=HOP,
        )
        rms = librosa.feature.rms(y=signal, frame_length=2048, hop_length=HOP)[0]
        feature_path = features / f"{item['id']}.npz"
        np.savez_compressed(
            feature_path,
            f0_hz=f0,
            voiced=voiced,
            voiced_probability=probability,
            rms=rms,
            sample_rate=sample_rate,
            hop_length=HOP,
        )
        item["feature_path"] = str(feature_path.relative_to(root))
    write_json(metadata / "automatic_passes_with_features.json", automatic)

    fields = [
        "id", "text", "pronunciation_ko", "translation_ko", "audio_path",
        "start_seconds", "end_seconds", "duration_seconds", "alignment_confidence",
        "review_priority", "review_flags", "include_in_training",
    ]
    with (metadata / "review_sheet.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in items:
            row = {key: item.get(key, "") for key in fields}
            row["review_flags"] = ";".join(item["review_flags"])
            writer.writerow(row)

    print(
        f"Built {len(items)} candidates: {len(automatic)} automatic passes, "
        f"{len(review)} review required; flags={dict(Counter(flag for item in items for flag in item['review_flags']))}"
    )


if __name__ == "__main__":
    main()
