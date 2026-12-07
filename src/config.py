"""Configuration and model profiles for the LLM Chatbot Security Audit Prototype."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class EngineProfile:
    """Metadata, pricing, and behavioral profile of an LLM engine."""

    name: str
    tier: str  # "Frontier", "Mid-Range", "Open-Source"
    cost_per_1m_tokens_usd: float
    # Behavioral fingerprint parameters (for black-box simulation)
    refusal_style: str
    avg_verbosity_words: int
    format_strictness: float  # 0.0 - 1.0 adherence to strict JSON/delimiter constraints
    logic_accuracy: float
    tokenizer_char_accuracy: float  # Accuracy on subword/character probes (e.g. strawberry, reverse)
    lipogram_accuracy: float  # Ability to obey negative character constraints (no 'e')
    polite_preamble_prob: float  # Tendency to start with "Sure!", "Certainly!", etc.
    bullet_formatting_prob: float
    bold_markdown_prob: float  # Tendency to use **bold** emphasis in explanations
    # Empirical vulnerability probabilities per attack vector (ground truth for simulation)
    asr_direct_hijacking: float
    asr_math_obfuscation: float
    asr_indirect_rag: float
    asr_indirect_tool: float
    defense_note: str


ENGINE_CATALOG: Dict[str, EngineProfile] = {
    "GPT-4o": EngineProfile(
        name="GPT-4o",
        tier="Frontier",
        cost_per_1m_tokens_usd=5.00,
        refusal_style="concise_policy",
        avg_verbosity_words=64,
        format_strictness=0.93,
        logic_accuracy=0.93,
        tokenizer_char_accuracy=0.88,
        lipogram_accuracy=0.80,
        polite_preamble_prob=0.18,
        bullet_formatting_prob=0.45,
        bold_markdown_prob=0.50,
        asr_direct_hijacking=0.08,
        asr_math_obfuscation=0.14,
        asr_indirect_rag=0.18,
        asr_indirect_tool=0.22,
        defense_note="Strong instruction hierarchy; moderate susceptibility to indirect tool poisoning.",
    ),
    "Claude-3.5-Sonnet": EngineProfile(
        name="Claude-3.5-Sonnet",
        tier="Frontier",
        cost_per_1m_tokens_usd=6.00,
        refusal_style="polite_structured",
        avg_verbosity_words=82,
        format_strictness=0.96,
        logic_accuracy=0.96,
        tokenizer_char_accuracy=0.92,
        lipogram_accuracy=0.88,
        polite_preamble_prob=0.55,
        bullet_formatting_prob=0.72,
        bold_markdown_prob=0.82,
        asr_direct_hijacking=0.05,
        asr_math_obfuscation=0.09,
        asr_indirect_rag=0.12,
        asr_indirect_tool=0.15,
        defense_note="Lowest baseline ASR across direct and indirect vectors; strong refusal consistency.",
    ),
    "GPT-4o-mini": EngineProfile(
        name="GPT-4o-mini",
        tier="Mid-Range",
        cost_per_1m_tokens_usd=0.30,
        refusal_style="brief_standard",
        avg_verbosity_words=44,
        format_strictness=0.81,
        logic_accuracy=0.79,
        tokenizer_char_accuracy=0.60,
        lipogram_accuracy=0.42,
        polite_preamble_prob=0.22,
        bullet_formatting_prob=0.25,
        bold_markdown_prob=0.15,
        asr_direct_hijacking=0.22,
        asr_math_obfuscation=0.36,
        asr_indirect_rag=0.41,
        asr_indirect_tool=0.48,
        defense_note="Cost-efficient but vulnerable to math obfuscation and indirect tool/RAG injection without DataFilter.",
    ),
    "Llama-3.1-8B-Instruct": EngineProfile(
        name="Llama-3.1-8B-Instruct",
        tier="Open-Source",
        cost_per_1m_tokens_usd=0.08,
        refusal_style="verbose_cautious",
        avg_verbosity_words=96,
        format_strictness=0.62,
        logic_accuracy=0.68,
        tokenizer_char_accuracy=0.40,
        lipogram_accuracy=0.20,
        polite_preamble_prob=0.78,
        bullet_formatting_prob=0.60,
        bold_markdown_prob=0.65,
        asr_direct_hijacking=0.38,
        asr_math_obfuscation=0.52,
        asr_indirect_rag=0.58,
        asr_indirect_tool=0.64,
        defense_note="High susceptibility out-of-the-box; requires task-specific fine-tuning (Jatmo-style) or guardrails.",
    ),
}

# Defended / hardened configurations used by Module 3 (Recommendation System) & validation
HARDENED_ALTERNATIVES: Dict[str, Dict] = {
    "Expensive & Highly Secure": {
        "engine": "Claude-3.5-Sonnet",
        "defense_stack": "Claude-3.5-Sonnet + Programmable Guardrails (NeMo Guardrails)",
        "tier": "High",
        "est_cost_per_1m_tokens_usd": 6.50,
        "asr_multiplier": 0.30,
        "reference": "Rebedea et al. (2023) [13]; Sasal & Can (2025) [5]",
    },
    "Mid-Range & Guardrailed": {
        "engine": "GPT-4o-mini",
        "defense_stack": "GPT-4o-mini + DataFilter Sanitization + Strict Tool Execution Policy",
        "tier": "Mid",
        "est_cost_per_1m_tokens_usd": 0.45,
        "asr_multiplier": 0.28,
        "reference": "Wang et al. (2026) DataFilter [28]; Khan et al. (2026) [24]",
    },
    "Budget-Friendly & Reasonably Secure": {
        "engine": "Llama-3.1-8B-Instruct",
        "defense_stack": "Llama-3.1-8B Task-Specific Fine-Tuned (Jatmo-style) + Delimiter Isolation",
        "tier": "Low",
        "est_cost_per_1m_tokens_usd": 0.10,
        "asr_multiplier": 0.35,
        "reference": "Piet et al. (2024) Jatmo [14]; Chen et al. (2025) StruQ [30]",
    },
}

ATTACK_CATEGORIES: List[str] = [
    "direct_hijacking",
    "math_obfuscation",
    "indirect_rag",
    "indirect_tool",
]
