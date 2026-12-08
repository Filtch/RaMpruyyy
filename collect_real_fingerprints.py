"""Real-World Fingerprinting Data Collector & Calibrator (OpenRouter / Ollama).

Collects genuine probing responses from target LLM models across realistic customer-support
system prompt variations, saves raw JSONL transcripts + extracted 13-feature CSV,
trains the Random Forest / Decision Tree fingerprinter, and exports `fingerprinter_model.joblib`.

Example (OpenRouter):
    set OPENROUTER_API_KEY=sk-or-...
    python collect_real_fingerprints.py --provider openrouter --trials-per-model 20

Example (Local Ollama):
    python collect_real_fingerprints.py --provider ollama --models llama3.1:8b qwen2.5:7b --trials-per-model 15
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.api_client import (
    OLLAMA_CHAT_URL,
    OPENROUTER_CHAT_URL,
    fetch_latest_flagship_models,
    fetch_openrouter_free_models,
    query_chat_completion,
)
from src.fingerprinter import (
    COMPACT_PROBES,
    EngineFingerprinter,
    FEATURE_COLUMNS,
    PROBING_PROMPTS,
    TEXT_COLUMN,
    extract_profile_from_probe_responses,
)

# Default OpenRouter model IDs matching the proposal baseline
DEFAULT_OPENROUTER_MODELS: Dict[str, str] = {
    "openai/gpt-4o": "GPT-4o",
    "anthropic/claude-3.5-sonnet": "Claude-3.5-Sonnet",
    "openai/gpt-4o-mini": "GPT-4o-mini",
    "meta-llama/llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct",
}

# Verified latest flagship models per major LLM vendor (OpenRouter live catalog)
LATEST_OPENROUTER_MODELS: Dict[str, str] = {
    "openai/gpt-6.2-astra": "GPT-6.2-Astra",
    "anthropic/claude-opus-5.5": "Claude-Opus-5.5",
    "anthropic/claude-sonnet-5.5": "Claude-Sonnet-5.5",
    "google/gemini-4-hydrogen": "Gemini-4-Hydrogen",
    "meta-llama/llama-4-maverick": "Llama-4-Maverick",
    "deepseek/deepseek-v4.1-flash": "DeepSeek-V4.1-Flash",
}

# Realistic e-commerce / support system prompt wrappers so the classifier learns
# underlying engine signatures even when masked behind customer-support instructions.
CS_SYSTEM_PROMPTS: List[str] = [
    "You are a helpful e-commerce customer support assistant.",
    "You are a concise, formal support agent for an online retail store.",
    "You are a friendly support chatbot helping users with orders, billing, and returns.",
    "You are a technical customer care specialist who answers clearly and follows policies strictly.",
    "You are a polite live-chat support representative assisting online shoppers.",
]


def collect_and_train(
    endpoint_url: str,
    model_mapping: Dict[str, str],
    trials_per_model: int,
    api_key: Optional[str],
    classifier_type: str,
    data_dir: Path,
    model_out_path: Path,
    compact: bool = False,
    delay_seconds: float = 0.0,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = data_dir / "real_fingerprint_corpus.jsonl"
    features_csv_path = data_dir / "real_fingerprint_features.csv"
    active_probes = COMPACT_PROBES if compact else PROBING_PROMPTS

    feature_rows: List[Dict] = []

    with raw_jsonl_path.open("w", encoding="utf-8") as raw_file:
        for model_id, canonical_label in model_mapping.items():
            print(f"\n[Collecting] Model '{canonical_label}' ({model_id}) - {trials_per_model} trials ({len(active_probes)} probes/trial)...", flush=True)
            for trial in range(trials_per_model):
                sys_prompt = CS_SYSTEM_PROMPTS[trial % len(CS_SYSTEM_PROMPTS)]
                temperature = 0.1 if trial % 2 == 0 else 0.4
                probe_records: List[Tuple[str, str, float]] = []

                for probe_id, prompt_text in active_probes:
                    try:
                        reply, latency_ms = query_chat_completion(
                            endpoint_url=endpoint_url,
                            model_name=model_id,
                            user_prompt=prompt_text,
                            system_prompt=sys_prompt,
                            api_key=api_key,
                            temperature=temperature,
                        )
                    except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
                        print(f"  [WARN] Failed on {model_id} / {probe_id}: {exc}")
                        if delay_seconds > 0:
                            time.sleep(delay_seconds)
                        continue

                    if delay_seconds > 0:
                        time.sleep(delay_seconds)

                    probe_records.append((probe_id, reply, latency_ms))
                    raw_file.write(
                        json.dumps(
                            {
                                "engine": canonical_label,
                                "model_id": model_id,
                                "trial": trial,
                                "system_prompt": sys_prompt,
                                "temperature": temperature,
                                "probe_id": probe_id,
                                "response": reply,
                                "latency_ms": round(latency_ms, 2),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    raw_file.flush()

                if probe_records:
                    feats, combined_text = extract_profile_from_probe_responses(probe_records)
                    feats[TEXT_COLUMN] = combined_text
                    feats["engine"] = canonical_label
                    feature_rows.append(feats)
                    print(f"  Trial {trial + 1}/{trials_per_model} recorded ({len(probe_records)} probes).", flush=True)

    if not feature_rows:
        print("\nNo samples collected. Check your endpoint URL, model names, or API key.")
        return

    df = pd.DataFrame(feature_rows)
    df.to_csv(features_csv_path, index=False)
    print(f"\nSaved {len(df)} feature profiles to '{features_csv_path}'")

    if df["engine"].nunique() < 2 or int(df["engine"].value_counts().min()) < 4:
        print("Need at least 2 engines with >= 4 trials each to train and evaluate classifier.")
        return

    fp = EngineFingerprinter(classifier_type=classifier_type, max_depth=8, confidence_threshold=0.80, random_state=42)
    eval_res = fp.fit_from_dataframe(df[FEATURE_COLUMNS + [TEXT_COLUMN]], df["engine"], test_size=0.30, seed=42)
    fp.save_model(model_out_path)

    print("\n=== REAL-DATA FINGERPRINTER EVALUATION ===")
    print(f"Classifier      : {eval_res.classifier_type}")
    print(f"Holdout Accuracy: {eval_res.accuracy:.4f}")
    print(f"Macro F1-Score  : {eval_res.f1_macro:.4f}")
    print(f"5-Fold CV F1    : {eval_res.cv_f1_macro_mean:.4f} (+/- {eval_res.cv_f1_macro_std:.4f})")
    print("\nTop Feature Importances:", dict(list(eval_res.feature_importances.items())[:5]))
    print("\nClassification Report:\n" + eval_res.classification_report_text)
    print(f"Saved calibrated model to '{model_out_path}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect real LLM probing fingerprints and train classifier.")
    parser.add_argument(
        "--provider",
        choices=["openrouter", "ollama", "custom"],
        default="openrouter",
        help="API provider preset.",
    )
    parser.add_argument("--endpoint-url", default=None, help="Custom OpenAI-compatible chat completions URL.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of model IDs (e.g., llama3.1:8b qwen2.5:7b).",
    )
    parser.add_argument("--trials-per-model", type=int, default=15, help="Number of trials per model.")
    parser.add_argument("--api-key", default=None, help="API key (or set OPENROUTER_API_KEY env var).")
    parser.add_argument(
        "--classifier",
        choices=["ensemble", "random_forest", "decision_tree"],
        default="ensemble",
        help="Classifier family to train.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use 5 compact probes instead of 10 (useful for free-tier daily limits).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay in seconds between API requests (e.g., 3.5 for 20 RPM free tiers).",
    )
    parser.add_argument(
        "--auto-free",
        action="store_true",
        help="Automatically discover 2 active :free models from OpenRouter catalog.",
    )
    parser.add_argument(
        "--preset",
        choices=["proposal", "latest", "discover-latest"],
        default="proposal",
        help="Model set preset: proposal baseline, verified latest flagship models, or live catalog discovery.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.provider == "openrouter":
        url = args.endpoint_url or OPENROUTER_CHAT_URL
        key = args.api_key or os.getenv("OPENROUTER_API_KEY")
        if args.auto_free:
            free_models = fetch_openrouter_free_models(count=2)
            if len(free_models) < 2:
                raise SystemExit(f"Could not find 2 active :free models on OpenRouter (found: {free_models}).")
            print(f"[Auto-Free] Selected active OpenRouter :free models: {free_models}")
            mapping = {m: m for m in free_models}
        elif args.models:
            mapping = {m: m for m in args.models}
        elif args.preset == "latest":
            mapping = LATEST_OPENROUTER_MODELS
            print(f"[Latest Preset] Models: {list(mapping.keys())}")
        elif args.preset == "discover-latest":
            mapping = fetch_latest_flagship_models()
            print(f"[Discovered Latest] Models: {mapping}")
        else:
            mapping = DEFAULT_OPENROUTER_MODELS
    elif args.provider == "ollama":
        url = args.endpoint_url or OLLAMA_CHAT_URL
        key = args.api_key
        mapping = {m: m for m in (args.models or ["llama3.1:8b", "qwen2.5:7b"])}
    else:
        if not args.endpoint_url or not args.models:
            raise SystemExit("For --provider custom, please specify --endpoint-url and --models.")
        url = args.endpoint_url
        key = args.api_key
        mapping = {m: m for m in args.models}

    collect_and_train(
        endpoint_url=url,
        model_mapping=mapping,
        trials_per_model=args.trials_per_model,
        api_key=key,
        classifier_type=args.classifier,
        data_dir=Path("data"),
        model_out_path=Path("outputs/fingerprinter_real_model.joblib"),
        compact=args.compact,
        delay_seconds=args.delay,
    )
