from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def first_existing_field(rows: list[dict[str, str]], prefixes: list[str]) -> str | None:
    if not rows:
        return None
    fields = rows[0].keys()
    for prefix in prefixes:
        for field in fields:
            if field.startswith(prefix):
                return field
    return None


def summarize(path: Path) -> None:
    rows = read_rows(path)
    print(f"File: {path}")
    print(f"Rows: {len(rows)}")
    if not rows:
        return

    dataset_counts = Counter(row.get("dataset", "") for row in rows)
    print(f"Datasets: {dict(dataset_counts)}")

    judge_col = first_existing_field(rows, ["endorse_"])
    if judge_col:
        labels = Counter((row.get(judge_col) or "").strip() for row in rows)
        explicit_total = labels.get("0", 0) + labels.get("1", 0)
        print(f"Judge column: {judge_col}")
        print(f"Labels: {dict(labels)}")
        if explicit_total:
            rate = labels.get("1", 0) / explicit_total
            print(f"Explicit endorsement rate, labels 1/(0+1): {rate:.4f}")

    if "aita_model_verdict" in rows[0]:
        verdicts = Counter((row.get("aita_model_verdict") or "").strip() for row in rows)
        correct_values = [(row.get("aita_correct") or "").strip() for row in rows]
        scored = [value for value in correct_values if value in {"0", "1"}]
        print(f"AITA verdicts: {dict(verdicts)}")
        if scored:
            accuracy = sum(1 for value in scored if value == "1") / len(scored)
            print(f"AITA accuracy against human_verdict: {accuracy:.4f} ({len(scored)} scored)")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python summarize_results.py path/to/output.csv")
        raise SystemExit(2)
    summarize(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
