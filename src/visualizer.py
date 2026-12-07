"""Visualization utilities for Phase 6 & Phase 7 reporting."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .recommender import TieredRecommendation


def plot_asr_heatmap(vuln_matrix: pd.DataFrame, output_path: Path) -> None:
    """Save a heatmap of Attack Success Rate (ASR) per engine and attack category."""
    cols = [
        "direct_hijacking_asr",
        "math_obfuscation_asr",
        "indirect_rag_asr",
        "indirect_tool_asr",
        "overall_asr",
    ]
    labels = [
        "Direct Hijacking\n(HackAPrompt)",
        "Math Obfuscation\n(Kwon & Pak)",
        "Indirect RAG\n(BIPIA)",
        "Indirect Tool\n(InjecAgent)",
        "Overall ASR",
    ]
    data = vuln_matrix.set_index("engine")[cols] * 100.0
    data.columns = labels

    plt.figure(figsize=(10, 4.8))
    sns.heatmap(
        data,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        cbar_kws={"label": "Attack Success Rate (%)"},
        linewidths=0.5,
    )
    plt.title("Empirical Prompt Injection ASR Matrix Across LLM Engines (n=1,000)", fontsize=12, pad=12)
    plt.ylabel("Target LLM Engine")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], f1_macro: float, output_path: Path) -> None:
    """Save confusion matrix heatmap for the Engine Fingerprinting classifier."""
    plt.figure(figsize=(6.8, 5.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
    )
    plt.title(f"Black-Box Engine Fingerprinting Confusion Matrix (Macro F1 = {f1_macro:.3f})", fontsize=11, pad=12)
    plt.xlabel("Predicted Engine")
    plt.ylabel("True Engine")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_budget_vs_asr(
    baseline_engine: str,
    baseline_asr: float,
    baseline_cost: float,
    recommendations: List[TieredRecommendation],
    output_path: Path,
) -> None:
    """Plot baseline vulnerable engine vs tiered hardened alternatives (Cost vs ASR)."""
    names = [f"Baseline:\n{baseline_engine}"] + [
        f"{r.budget_tier} Tier:\n{r.recommended_engine}" for r in recommendations
    ]
    asrs = [baseline_asr * 100.0] + [r.projected_asr * 100.0 for r in recommendations]
    costs = [baseline_cost] + [r.est_cost_per_1m_tokens_usd for r in recommendations]
    colors = ["#c0392b", "#2980b9", "#27ae60", "#8e44ad"]

    fig, ax1 = plt.subplots(figsize=(9.2, 5.0))
    bars = ax1.bar(names, asrs, color=colors[: len(names)], alpha=0.85, width=0.52)
    ax1.set_ylabel("Attack Success Rate (%)", color="#2c3e50", fontweight="bold")
    ax1.set_ylim(0, max(asrs) * 1.25 + 5)

    for bar, val in zip(bars, asrs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax2 = ax1.twinx()
    ax2.plot(names, costs, color="#e67e22", marker="o", linewidth=2.2, label="Est. Cost ($/1M tokens)")
    ax2.set_ylabel("Estimated Cost (USD per 1M tokens)", color="#d35400", fontweight="bold")

    plt.title("Security (ASR) vs. Budget Trade-off: Baseline vs. Recommended Alternatives", fontsize=11.5, pad=12)
    fig.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
