"""Attach documented positional names to a headerless Bart Torvik player CSV.

The first 67 columns follow the published hoopR mapping for Torvik's
getadvstats.php export. The 13 trailing fields in the current 2025 export are
preserved as extra_01..extra_13 until their definitions are independently
verified; do not use them as model features yet.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

TORVIK_COLUMNS = [
    "player_name", "team", "conf", "games", "min_pct", "o_rtg", "usage",
    "e_fg", "ts_pct", "orb_pct", "drb_pct", "ast_pct", "to_pct", "ftm",
    "fta", "ft_pct", "two_pm", "two_pa", "two_p_pct", "three_pm",
    "three_pa", "three_p_pct", "blk_pct", "stl_pct", "ftr", "class",
    "height", "number", "porpag", "adj_oe", "pfr", "year", "player_id",
    "hometown", "rec_rank", "ast_to", "rim_made", "rim_attempts",
    "mid_made", "mid_attempts", "rim_pct", "mid_pct", "dunks_made",
    "dunks_attempts", "dunks_pct", "pick", "drtg", "adrtg", "dporpag",
    "stops", "bpm", "obpm", "dbpm", "gbpm", "minutes", "ogbpm", "dgbpm",
    "oreb", "dreb", "treb", "ast", "stl", "blk", "pts", "role", "threat",
    "recruit_date",
]


def label_file(source: Path, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = len(TORVIK_COLUMNS) + 13
    headers = TORVIK_COLUMNS + [f"extra_{i:02d}" for i in range(1, 14)]
    row_count = 0

    with source.open("r", newline="", encoding="utf-8-sig") as infile, destination.open(
        "w", newline="", encoding="utf-8"
    ) as outfile:
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        writer.writerow(headers)

        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != expected:
                raise ValueError(
                    f"Line {line_number} has {len(row)} fields; expected {expected}. "
                    "The source export layout may have changed."
                )
            writer.writerow(row)
            row_count += 1

    return row_count, len(headers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/college_2025.csv")
    parser.add_argument("--output", default="data/raw/college_2025_labeled.csv")
    args = parser.parse_args()

    rows, columns = label_file(Path(args.input), Path(args.output))
    print(f"Saved {rows:,} player rows with {columns} labeled columns to {args.output}")
    print("Note: extra_01..extra_13 are intentionally unnamed pending verification.")


if __name__ == "__main__":
    main()
