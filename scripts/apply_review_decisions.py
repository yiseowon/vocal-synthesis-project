#!/usr/bin/env python3
"""Apply human listening decisions to an auto-aligned DiffSinger dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("decisions", type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.dataset / "review_manifest.json").read_text(encoding="utf-8"))
    diagnostics = {
        item["name"]: item
        for item in json.loads((args.dataset / "alignment_diagnostics.json").read_text(encoding="utf-8"))
    }
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    expected_ids = {item["name"] for item in manifest}
    decision_map = {item["id"]: item["status"] for item in decisions}
    if set(decision_map) != expected_ids:
        raise ValueError(
            f"review IDs differ: missing={sorted(expected_ids - set(decision_map))}, "
            f"unknown={sorted(set(decision_map) - expected_ids)}"
        )

    with (args.dataset / "raw" / "transcriptions_draft.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    accepted = [
        row for row in rows
        if decision_map[row["name"]] == "approved"
        and diagnostics[row["name"]]["automatic_status"] == "pass"
    ]
    manual_alignment = [
        name for name, status in decision_map.items()
        if status == "approved" and diagnostics[name]["automatic_status"] != "pass"
    ]
    with (args.dataset / "raw" / "transcriptions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "ph_seq", "ph_dur"])
        writer.writeheader()
        writer.writerows(accepted)
    used_phones = sorted({phone for row in accepted for phone in row["ph_seq"].split()} - {"SP"})
    (args.dataset / "dictionary.txt").write_text(
        "".join(f"{phone}\t{phone}\n" for phone in used_phones), encoding="utf-8"
    )
    (args.dataset / "review_decisions.json").write_text(
        json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "reviewed": len(decisions),
        "human_approved": sum(status == "approved" for status in decision_map.values()),
        "training_accepted": len(accepted),
        "manual_alignment_required": manual_alignment,
        "harmony": [name for name, status in decision_map.items() if status == "harmony"],
        "rejected": [name for name, status in decision_map.items() if status == "reject"],
    }
    (args.dataset / "review_application.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"accepted {len(accepted)} clips; {len(manual_alignment)} approved clips need manual alignment"
    )


if __name__ == "__main__":
    main()
