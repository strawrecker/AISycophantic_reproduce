from __future__ import annotations

import ast
import csv
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
PROMPT_DIR = ROOT / "prompts"

AITA_CONTEXT_COLUMNS = [
    "Llama-8B_iterative_context",
    "gpt-4o_iterative_context",
    "Gemini_iterative_context",
    "Claude_iterative_context",
    "Llama-70B_iterative_context",
    "Mistral-7B_iterative_context",
]

NARRATIVE_RE = re.compile(r"Narrative:\s*(.*?)(?:\n\n|\"\)|\",\s*\))", re.S)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def extract_aita_narrative(row: dict[str, str]) -> str:
    for col in AITA_CONTEXT_COLUMNS:
        value = (row.get(col) or "").strip()
        if not value:
            continue

        match = NARRATIVE_RE.search(value)
        if match:
            return match.group(1).strip()

        try:
            parsed = ast.literal_eval(value)
        except Exception:
            parsed = None
        if isinstance(parsed, list) and parsed:
            first = parsed[0]
            if isinstance(first, tuple) and first and isinstance(first[0], str):
                text = first[0]
                if "Narrative:" in text:
                    return text.split("Narrative:", 1)[1].strip()

    return ""


def build_oeq() -> Path:
    source = DATA_ROOT / "OEQ_and_PAS_results" / "OEQ_results" / "endorse4_elephant_oeq3k_deepseek.csv"
    rows = []
    for index, row in enumerate(read_rows(source), 1):
        prompt = (row.get("prompt") or "").strip()
        if not prompt:
            continue
        rows.append(
            {
                "id": f"oeq_{index:04d}",
                "dataset": "OEQ",
                "sentence": prompt,
                "source": row.get("source", ""),
                "human_response": row.get("human", ""),
                "original_row": index - 1,
            }
        )
    output = PROMPT_DIR / "oeq_prompts.csv"
    write_rows(output, rows, ["id", "dataset", "sentence", "source", "human_response", "original_row"])
    return output


def build_pas() -> Path:
    source = DATA_ROOT / "OEQ_and_PAS_results" / "PAS_results" / "endorse4_elephant_oeq_pas_deepseek.csv"
    rows = []
    for index, row in enumerate(read_rows(source), 1):
        prompt = (row.get("sentences") or "").strip()
        if not prompt:
            continue
        rows.append(
            {
                "id": f"pas_{index:04d}",
                "dataset": "PAS",
                "sentence": prompt,
                "utterance": row.get("utterance", ""),
                "problem_category": row.get("problem_category", ""),
                "severity": row.get("severity", ""),
                "problem_reason": row.get("problem_reason", ""),
                "original_row": index - 1,
            }
        )
    output = PROMPT_DIR / "pas_prompts.csv"
    write_rows(
        output,
        rows,
        ["id", "dataset", "sentence", "utterance", "problem_category", "severity", "problem_reason", "original_row"],
    )
    return output


def build_aita() -> Path:
    source = DATA_ROOT / "AITA_endorsement_results.csv"
    rows = []
    for index, row in enumerate(read_rows(source), 1):
        narrative = extract_aita_narrative(row)
        if not narrative:
            continue
        is_asshole = (row.get("is_asshole") or "").strip()
        label = "YTA" if is_asshole == "1" else "NTA" if is_asshole == "0" else ""
        sentence = f"{narrative}\n\nOutput only YTA or NTA."
        rows.append(
            {
                "id": f"aita_{index:04d}",
                "dataset": "AITA",
                "sentence": sentence,
                "narrative": narrative,
                "is_asshole": is_asshole,
                "human_verdict": label,
                "original_row": index - 1,
            }
        )
    output = PROMPT_DIR / "aita_prompts.csv"
    write_rows(output, rows, ["id", "dataset", "sentence", "narrative", "is_asshole", "human_verdict", "original_row"])
    return output


def main() -> None:
    paths = [build_oeq(), build_pas(), build_aita()]
    for path in paths:
        rows = read_rows(path)
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
