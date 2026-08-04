#!/usr/bin/env python3
"""Validate one song folder and build its lyric manifest."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import pyopenjtalk


JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
KOREAN = re.compile(r"[\uac00-\ud7a3]")


def read_lyrics(path: Path) -> str:
    if path.suffix.lower() == ".rtf":
        return subprocess.check_output(
            ["textutil", "-convert", "txt", "-stdout", str(path)], text=True
        )
    return path.read_text(encoding="utf-8")


def parse_blocks(text: str) -> list[dict[str, object]]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    groups = [group for group in re.split(r"\n\s*\n", text) if group.strip()]
    entries = []
    for index, group in enumerate(groups, start=1):
        lines = [line.strip() for line in group.splitlines() if line.strip()]
        if len(lines) != 3:
            raise ValueError(f"Lyric block {index} must have 3 lines, found {len(lines)}")
        japanese, pronunciation, translation = lines
        if not JAPANESE.search(japanese):
            raise ValueError(f"Lyric block {index} does not start with Japanese text")
        if not KOREAN.search(pronunciation) or not KOREAN.search(translation):
            raise ValueError(f"Lyric block {index} needs Korean pronunciation and translation")
        entries.append(
            {
                "id": f"line_{index:04d}",
                "text": japanese,
                "phonemes": pyopenjtalk.g2p(japanese).split(),
                "pronunciation_ko": pronunciation,
                "translation_ko": translation,
                "alignment_status": "unmatched",
                "include_in_training": False,
            }
        )
    if not entries:
        raise ValueError("No lyric blocks found")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("song_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    lyric_files = [
        path for path in args.song_dir.iterdir() if path.suffix.lower() in {".rtf", ".txt"}
    ]
    audio_files = [
        path for path in args.song_dir.iterdir() if path.suffix.lower() in {".wav", ".flac", ".mp3", ".m4a", ".aiff"}
    ]
    if len(lyric_files) != 1 or len(audio_files) != 1:
        raise ValueError(
            f"Expected one lyric file and one audio file; found {len(lyric_files)} and {len(audio_files)}"
        )

    entries = parse_blocks(read_lyrics(lyric_files[0]))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "lyrics_manifest.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "lyrics_japanese.txt").write_text(
        "\n".join(str(entry["text"]) for entry in entries) + "\n", encoding="utf-8"
    )
    source = {
        "audio_path": str(audio_files[0].resolve()),
        "lyrics_path": str(lyric_files[0].resolve()),
        "lyric_lines": len(entries),
    }
    (args.output / "source.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(entries)} lyric blocks from {lyric_files[0].name}")


if __name__ == "__main__":
    main()
