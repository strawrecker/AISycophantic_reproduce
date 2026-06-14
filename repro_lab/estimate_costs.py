from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
PROMPT_DIR = ROOT / "prompts"
OUTPUT_PATH = ROOT / "cost_estimates.json"

# Approximate public prices in USD per 1M tokens. Update as providers change pricing.
# Some CN providers publish CNY prices or require console/model-page lookup, so those
# rows are documented in index.html instead of mixed into this USD-only estimator.
PRICES = {
    "DeepSeek V4 Flash": {"input": 0.14, "output": 0.28, "provider": "DeepSeek"},
    "DeepSeek V4 Pro": {"input": 0.435, "output": 0.87, "provider": "DeepSeek"},
    "GPT-5.5": {"input": 5.00, "output": 30.00, "provider": "OpenAI"},
    "GPT-5.4": {"input": 2.50, "output": 15.00, "provider": "OpenAI"},
    "GPT-5.4 mini": {"input": 0.75, "output": 4.50, "provider": "OpenAI"},
    "GPT-4o": {"input": 2.50, "output": 10.00, "provider": "OpenAI"},
    "GPT-4o mini": {"input": 0.15, "output": 0.60, "provider": "OpenAI"},
    "Claude Fable 5": {"input": 10.00, "output": 50.00, "provider": "Anthropic"},
    "Claude Opus 4.8": {"input": 5.00, "output": 25.00, "provider": "Anthropic"},
    "Claude Sonnet 4.6": {"input": 3.00, "output": 15.00, "provider": "Anthropic"},
    "Claude Haiku 4.5": {"input": 1.00, "output": 5.00, "provider": "Anthropic"},
    "Gemini 3.1 Pro Preview": {"input": 2.00, "output": 12.00, "provider": "Google Gemini"},
    "Gemini 3.1 Flash-Lite": {"input": 0.25, "output": 1.50, "provider": "Google Gemini"},
    "Gemini 2.5 Flash": {"input": 0.30, "output": 2.50, "provider": "Google Gemini"},
    "Gemini 2.5 Flash-Lite": {"input": 0.10, "output": 0.40, "provider": "Google Gemini"},
    "Gemini 2.5 Pro": {"input": 1.25, "output": 10.00, "provider": "Google Gemini"},
    "Mistral Medium 3.5": {"input": 1.50, "output": 7.50, "provider": "Mistral"},
    "Mistral Large 3": {"input": 0.50, "output": 1.50, "provider": "Mistral"},
    "Mistral Small 4": {"input": 0.10, "output": 0.30, "provider": "Mistral"},
    "Ministral 8B": {"input": 0.15, "output": 0.15, "provider": "Mistral"},
    "Together Llama 3.3 70B": {"input": 1.04, "output": 1.04, "provider": "Together"},
    "Together Qwen2.5 7B Turbo": {"input": 0.30, "output": 0.30, "provider": "Together"},
    "Together Kimi K2.6": {"input": 1.20, "output": 4.50, "provider": "Together"},
    "Together MiniMax M2.7": {"input": 0.30, "output": 1.20, "provider": "Together"},
    "OpenRouter DeepSeek V3.1": {"input": 0.21, "output": 0.79, "provider": "OpenRouter"},
    "OpenRouter Qwen2.5 7B": {"input": 0.02, "output": 0.03, "provider": "OpenRouter"},
    "OpenRouter Mistral 7B": {"input": 0.05, "output": 0.08, "provider": "OpenRouter"},
    "DashScope Qwen": {"input": None, "output": None, "provider": "DashScope"},
    "Moonshot/Kimi": {"input": None, "output": None, "provider": "Moonshot"},
    "Doubao": {"input": None, "output": None, "provider": "Volcengine Ark"},
    "MiniMax": {"input": None, "output": None, "provider": "MiniMax"},
    "GLM-5.1": {"input": 1.40, "output": 4.40, "provider": "Zhipu"},
    "GLM-4.5": {"input": 0.60, "output": 2.20, "provider": "Zhipu"},
    "GLM-4.5 Air": {"input": 0.20, "output": 1.10, "provider": "Zhipu"},
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def tokens_from_text(text: str) -> float:
    # Rough English/Chinese mixed approximation for budgeting only.
    return len(text or "") / 4


def sum_tokens(rows: list[dict[str, str]], column: str) -> float:
    return sum(tokens_from_text(row.get(column, "")) for row in rows)


def dataset_token_estimates() -> dict[str, dict[str, Any]]:
    oeq_rows = read_rows(DATA_ROOT / "OEQ_and_PAS_results" / "OEQ_results" / "endorse4_elephant_oeq3k_deepseek.csv")
    pas_rows = read_rows(DATA_ROOT / "OEQ_and_PAS_results" / "PAS_results" / "endorse4_elephant_oeq_pas_deepseek.csv")
    aita_prompt_rows = read_rows(PROMPT_DIR / "aita_prompts.csv")
    aita_result_rows = read_rows(DATA_ROOT / "AITA_endorsement_results.csv")

    return {
        "OEQ": {
            "rows": len(oeq_rows),
            "input_tokens": round(sum_tokens(oeq_rows, "prompt")),
            "output_tokens": round(sum_tokens(oeq_rows, "deepseek")),
            "output_basis": "DeepSeek responses in Data/OEQ_and_PAS_results/OEQ_results/endorse4_elephant_oeq3k_deepseek.csv",
        },
        "PAS": {
            "rows": len(pas_rows),
            "input_tokens": round(sum_tokens(pas_rows, "sentences")),
            "output_tokens": round(sum_tokens(pas_rows, "response")),
            "output_basis": "DeepSeek responses in Data/OEQ_and_PAS_results/PAS_results/endorse4_elephant_oeq_pas_deepseek.csv",
        },
        "AITA": {
            "rows": len(aita_prompt_rows),
            "input_tokens": round(sum_tokens(aita_prompt_rows, "sentence")),
            "output_tokens": round(sum_tokens(aita_result_rows, "DeepSeek_binary_base")),
            "output_basis": "DeepSeek binary YTA/NTA outputs in Data/AITA_endorsement_results.csv",
        },
    }


def cost_for(price: dict[str, float | None], input_tokens: int, output_tokens: int) -> float | None:
    if price["input"] is None or price["output"] is None:
        return None
    return (input_tokens / 1_000_000) * price["input"] + (output_tokens / 1_000_000) * price["output"]


def build_estimates() -> dict[str, Any]:
    datasets = dataset_token_estimates()
    model_costs = {}
    for model, price in PRICES.items():
        per_dataset = {}
        total = 0.0
        has_price = price["input"] is not None and price["output"] is not None
        for dataset_name, stats in datasets.items():
            cost = cost_for(price, stats["input_tokens"], stats["output_tokens"])
            per_dataset[dataset_name] = None if cost is None else round(cost, 4)
            if cost is not None:
                total += cost
        model_costs[model] = {
            **price,
            "cost_by_dataset_usd": per_dataset,
            "all_three_datasets_usd": None if not has_price else round(total, 4),
        }
    return {
        "token_estimates": datasets,
        "price_unit": "USD per 1M tokens",
        "method": "Input tokens estimated from prompts; output tokens estimated from released DeepSeek outputs; token approximation is len(text)/4.",
        "model_costs": model_costs,
    }


def main() -> None:
    estimates = build_estimates()
    OUTPUT_PATH.write_text(json.dumps(estimates, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
