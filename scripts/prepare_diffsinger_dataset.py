#!/usr/bin/env python3
"""Export non-destructive phrase clips and Japanese phone labels for DiffSinger."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import numpy as np
import pyopenjtalk


@dataclass
class Unit:
    segment: int
    start: float
    end: float
    lines: list[dict[str, object]]


def pack_units(units: list[Unit], minimum: float, maximum: float, max_gap: float) -> list[list[Unit]]:
    """Pack whole Whisper segments without ever cutting inside a recognized phrase."""
    groups: list[list[Unit]] = []
    current: list[Unit] = []
    for unit in units:
        gap = unit.start - current[-1].end if current else 0.0
        combined = unit.end - current[0].start if current else 0.0
        if current and (gap > max_gap or (combined > maximum and current[-1].end - current[0].start >= minimum)):
            groups.append(current)
            current = []
        current.append(unit)
    if current:
        if groups and current[-1].end - current[0].start < minimum:
            previous = groups[-1]
            if current[-1].end - previous[0].start <= maximum:
                previous.extend(current)
            else:
                groups.append(current)
        else:
            groups.append(current)
    return groups


def normalized_phones(text: str) -> list[str]:
    # Narabas does not distinguish devoiced I/U, but it does distinguish moraic N from /n/.
    return [{"I": "i", "U": "u"}.get(phone, phone) for phone in pyopenjtalk.g2p(text).split() if phone != "pau"]


def align_phones(expected: list[str], observed: list[str]) -> list[tuple[int, int, bool]]:
    """Return a monotonic minimum-edit alignment as expected/observed index pairs."""
    directions = np.empty((len(expected) + 1, len(observed) + 1), dtype=np.uint8)
    previous = np.arange(len(observed) + 1, dtype=np.int32)
    directions[0, 1:] = 2
    directions[1:, 0] = 1
    for i, phone in enumerate(expected, start=1):
        current = np.empty(len(observed) + 1, dtype=np.int32)
        current[0] = i
        for j, other in enumerate(observed, start=1):
            choices = (previous[j - 1] + (phone != other), previous[j] + 1, current[j - 1] + 1)
            direction = int(np.argmin(choices))
            current[j] = choices[direction]
            directions[i, j] = direction
        previous = current
    result = []
    i, j = len(expected), len(observed)
    while i or j:
        direction = int(directions[i, j])
        if i and j and direction == 0:
            result.append((i - 1, j - 1, expected[i - 1] == observed[j - 1]))
            i -= 1
            j -= 1
        elif i and (not j or direction == 1):
            i -= 1
        else:
            j -= 1
    return result[::-1]


def load_units(work_dir: Path, min_confidence: float, max_line_span: float) -> tuple[list[Unit], list[str]]:
    metadata = work_dir / "metadata"
    lines = json.loads((metadata / "lyrics_manifest.json").read_text(encoding="utf-8"))
    segments = json.loads((metadata / "whisper" / "vocals.json").read_text(encoding="utf-8"))["segments"]
    expected, expected_lines = [], []
    for line_index, line in enumerate(lines):
        phones = normalized_phones(str(line["text"]))
        line["phonemes"] = phones
        expected.extend(phones)
        expected_lines.extend([line_index] * len(phones))
    observed, observed_times = [], []
    for segment in segments:
        for word in segment.get("words", []):
            if "start" not in word or "end" not in word:
                continue
            phones = normalized_phones(str(word["word"]))
            observed.extend(phones)
            observed_times.extend([(float(word["start"]), float(word["end"]))] * len(phones))

    matched: dict[int, list[tuple[float, float, bool]]] = {}
    for expected_index, observed_index, exact in align_phones(expected, observed):
        matched.setdefault(expected_lines[expected_index], []).append((*observed_times[observed_index], exact))
    units, unaligned = [], []
    for line_index, line in enumerate(lines):
        points = matched.get(line_index, [])
        if not points:
            unaligned.append(str(line["id"]))
            continue
        line["alignment_confidence"] = sum(exact for _, _, exact in points) / len(line["phonemes"])
        start, end = min(p[0] for p in points), max(p[1] for p in points)
        if line["alignment_confidence"] < min_confidence or end - start > max_line_span:
            unaligned.append(str(line["id"]))
            continue
        units.append(Unit(line_index, start, end, [line]))
    return units, unaligned


def export_song(work_dir: Path, output: Path, args: argparse.Namespace) -> list[dict[str, object]]:
    source = work_dir / "dataset" / "audio" / "vocals.wav"
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    duration = len(audio) / sample_rate
    units, unaligned = load_units(work_dir, args.min_line_confidence, args.max_line_span)
    groups = pack_units(units, args.min_seconds, args.max_seconds, args.max_gap)
    records = []
    for index, group in enumerate(groups, start=1):
        name = f"{work_dir.name}_{index:04d}"
        start = max(0.0, group[0].start - args.pad_before)
        end = min(duration, group[-1].end + args.pad_after)
        lines = [line for unit in group for line in unit.lines]
        phones = [str(phone) for line in lines for phone in line["phonemes"]]
        text = "".join(str(line["text"]) for line in lines)
        confidence = min(float(line["alignment_confidence"]) for line in lines)
        clip = audio[round(start * sample_rate) : round(end * sample_rate)]
        sf.write(output / "raw" / "wavs" / f"{name}.wav", clip, sample_rate, subtype="PCM_16")
        (output / "raw" / "labels" / f"{name}.lab").write_text(" ".join(phones) + "\n", encoding="utf-8")
        records.append(
            {
                "name": name,
                "song": work_dir.name,
                "text": text,
                "ph_seq": " ".join(phones),
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "line_indices": [unit.segment for unit in group],
                "line_ids": [line["id"] for line in lines],
                "min_alignment_confidence": round(confidence, 3),
                "alignment_method": "global_phone_edit_alignment_v1",
                "review_status": "review_required",
            }
        )
    if unaligned:
        print(f"warning: {work_dir.name}: {len(unaligned)} unaligned lyric lines")
    return records


def self_check() -> None:
    units = [Unit(0, 0, 3, []), Unit(1, 3.1, 6, []), Unit(2, 9, 12, [])]
    groups = pack_units(units, minimum=5, maximum=10, max_gap=1)
    assert [[unit.segment for unit in group] for group in groups] == [[0, 1], [2]]
    assert all(group[0].start <= group[-1].end for group in groups)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work_dirs", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/diffsinger-draft"))
    parser.add_argument("--min-seconds", type=float, default=5.0)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--max-gap", type=float, default=1.5)
    parser.add_argument("--min-line-confidence", type=float, default=0.60)
    parser.add_argument("--max-line-span", type=float, default=10.0)
    parser.add_argument("--pad-before", type=float, default=0.20)
    parser.add_argument("--pad-after", type=float, default=0.30)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_check()
        print("self-check passed")
        return
    if not args.work_dirs:
        parser.error("at least one work directory is required")

    for child in ("raw/wavs", "raw/labels"):
        (args.output / child).mkdir(parents=True, exist_ok=True)
    records = [record for work_dir in args.work_dirs for record in export_song(work_dir, args.output, args)]
    (args.output / "review_manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "review_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["name", "song", "text", "duration", "min_alignment_confidence", "review_status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: record[field] for field in fields} for record in records)
    total = sum(float(record["duration"]) for record in records)
    print(f"exported {len(records)} phrases ({total / 60:.1f} min) to {args.output}")


if __name__ == "__main__":
    main()
