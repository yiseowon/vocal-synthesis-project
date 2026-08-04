#!/usr/bin/env python3
"""Create a local Whisper timing draft for one separated vocal track."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx_whisper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="mlx-community/whisper-large-v3-mlx")
    args = parser.parse_args()

    result = mlx_whisper.transcribe(
        str(args.audio),
        path_or_hf_repo=args.model,
        language="ja",
        task="transcribe",
        word_timestamps=True,
        condition_on_previous_text=False,
        verbose=False,
    )
    result["model"] = args.model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Created {len(result['segments'])} timestamp segments in {args.output}")


if __name__ == "__main__":
    main()
