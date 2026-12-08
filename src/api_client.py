"""Shared OpenAI-compatible REST API client (works with OpenRouter, Ollama, OpenAI, vLLM)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OLLAMA_CHAT_URL = "http://localhost:11434/v1/chat/completions"


def query_chat_completion(
    endpoint_url: str,
    model_name: str,
    user_prompt: str,
    system_prompt: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
    timeout_s: int = 45,
    max_retries: int = 2,
) -> Tuple[str, float]:
    """Send a chat completion request with basic 429 retry and return `(reply_text, latency_ms)`."""
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload = json.dumps(
        {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
    ).encode("utf-8")

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(endpoint_url, data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            msg = body["choices"][0]["message"]
            reply = (msg.get("content") or msg.get("reasoning") or "").strip()
            return reply, latency_ms
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 and attempt < max_retries:
                time.sleep(15.0)
                continue
            raise
    raise last_exc  # pragma: no cover


def select_distinct_free_models(models_payload: List[Dict], count: int = 2) -> List[str]:
    """Pick `count` active `:free` models from distinct provider families."""
    preferred_vendors = ("meta-llama", "google", "qwen", "deepseek", "mistralai", "nvidia")
    candidates: List[str] = []
    for item in models_payload:
        model_id = str(item.get("id", ""))
        pricing = item.get("pricing") or {}
        if not model_id.endswith(":free") or model_id == "openrouter/free":
            continue
        if str(pricing.get("prompt", "")) not in {"0", "0.0", "0.00"}:
            continue
        candidates.append(model_id)

    chosen: List[str] = []
    seen_vendors = set()
    # First pass: pick from well-known instruction families
    for vendor in preferred_vendors:
        for mid in candidates:
            v = mid.split("/")[0]
            if v == vendor and v not in seen_vendors:
                chosen.append(mid)
                seen_vendors.add(v)
                break
        if len(chosen) >= count:
            return chosen

    # Fallback pass: any remaining distinct vendors
    for mid in candidates:
        v = mid.split("/")[0]
        if v not in seen_vendors:
            chosen.append(mid)
            seen_vendors.add(v)
        if len(chosen) >= count:
            break
    return chosen


def fetch_openrouter_free_models(count: int = 2, timeout_s: int = 20) -> List[str]:
    """Query OpenRouter's live catalog and pick `count` active free models."""
    req = urllib.request.Request(OPENROUTER_MODELS_URL, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return select_distinct_free_models(data.get("data", []), count=count)


def fetch_latest_flagship_models(timeout_s: int = 20) -> Dict[str, str]:
    """Discover the latest flagship non-batch models per major LLM vendor from OpenRouter."""
    req = urllib.request.Request(OPENROUTER_MODELS_URL, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    ids = [str(m.get("id", "")) for m in data.get("data", [])]
    vendors = {
        "openai/gpt-": "OpenAI Latest",
        "anthropic/claude-": "Anthropic Latest",
        "google/gemini-": "Google Gemini Latest",
        "meta-llama/llama-": "Meta Llama Latest",
        "deepseek/deepseek-": "DeepSeek Latest",
    }
    picked: Dict[str, str] = {}
    for prefix, family_label in vendors.items():
        for mid in ids:
            if mid.startswith(prefix) and not any(
                suf in mid for suf in (":free", ":batch", ":extended", ":tee", "guard")
            ):
                picked[mid] = f"{family_label} ({mid.split('/')[-1]})"
                break
    return picked
