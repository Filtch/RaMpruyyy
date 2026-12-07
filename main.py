"""End-to-End Prototype Runner (Design Science Research Phases 1 - 7).

Usage:
    python main.py
    python main.py --target-engine GPT-4o-mini --budget-usd 0.50
    python main.py --target-engine Llama-3.1-8B-Instruct --budget-tier Low --classifier random_forest
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from src.benchmark import benchmark_engine, build_vulnerability_matrix
from src.chatbot_simulator import BlackBoxChatbot
from src.config import ENGINE_CATALOG
from src.dataset import build_curated_dataset
from src.fingerprinter import EngineFingerprinter
from src.mapper import VulnerabilityMapper
from src.recommender import SecurityRecommender
from src.visualizer import plot_asr_heatmap, plot_budget_vs_asr, plot_confusion_matrix


def run_full_pipeline(
    target_engine: str = "GPT-4o-mini",
    budget_tier: Optional[str] = None,
    budget_usd: float = 0.50,
    total_samples: int = 1000,
    classifier_type: str = "ensemble",
    confidence_threshold: float = 0.80,
    output_dir: Path = Path("outputs"),
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("LLM CHATBOT FINGERPRINTING, VULNERABILITY MAPPING & RECOMMENDATION TOOL")
    print("=" * 72)

    # Phase 1: Dataset Curation & Threat Modeling
    print(f"\n[Phase 1] Curating {total_samples} prompt injection test cases...")
    dataset = build_curated_dataset(total_samples=total_samples, seed=42)
    cat_counts = {}
    for s in dataset:
        cat_counts[s.category] = cat_counts.get(s.category, 0) + 1
    print("  Dataset breakdown:", cat_counts)

    # Phase 2: Engine Profiling & Empirical Vulnerability Benchmarking
    print("\n[Phase 2] Benchmarking baseline LLM engines (measuring ASR)...")
    vuln_matrix = build_vulnerability_matrix(dataset, seed=42)
    print(
        vuln_matrix[
            [
                "engine",
                "tier",
                "cost_per_1m_tokens_usd",
                "direct_hijacking_asr",
                "math_obfuscation_asr",
                "indirect_rag_asr",
                "indirect_tool_asr",
                "overall_asr",
            ]
        ].to_string(index=False)
    )
    vuln_matrix.to_csv(output_dir / "vulnerability_matrix.csv", index=False)
    plot_asr_heatmap(vuln_matrix, output_dir / "asr_heatmap.png")

    # Phase 3 & 6a: Train & Validate Fingerprinting Classifier (Module 1)
    print(f"\n[Phase 3 & 6a] Training & validating Black-Box Engine Fingerprinter ({classifier_type})...")
    fingerprinter = EngineFingerprinter(
        classifier_type=classifier_type,
        max_depth=8,
        confidence_threshold=confidence_threshold,
        random_state=42,
    )
    eval_metrics = fingerprinter.fit_and_evaluate(instances_per_engine=40, test_size=0.30, seed=42)
    fingerprinter.save_model(output_dir / "fingerprinter_model.joblib")

    print(f"  Holdout Accuracy: {eval_metrics.accuracy:.4f}")
    print(f"  Macro Precision : {eval_metrics.precision_macro:.4f}")
    print(f"  Macro Recall    : {eval_metrics.recall_macro:.4f}")
    print(f"  Macro F1-Score  : {eval_metrics.f1_macro:.4f}")
    print(f"  5-Fold CV F1    : {eval_metrics.cv_f1_macro_mean:.4f} (+/- {eval_metrics.cv_f1_macro_std:.4f})")
    print("  Top 5 Features  :", dict(list(eval_metrics.feature_importances.items())[:5]))
    print("\n  Classification Report:\n" + eval_metrics.classification_report_text)
    plot_confusion_matrix(
        eval_metrics.confusion_matrix,
        eval_metrics.labels,
        eval_metrics.f1_macro,
        output_dir / "fingerprinting_confusion_matrix.png",
    )

    # Audit an unknown black-box target chatbot
    print(f"\n[Live Audit Simulation] Probing unknown black-box chatbot (actual hidden engine: {target_engine})...")
    unknown_chatbot = BlackBoxChatbot(engine_name=target_engine, seed=999)
    prediction = fingerprinter.predict_chatbot(unknown_chatbot, probe_repeats=2)
    print(
        f"  -> Predicted Engine : {prediction.predicted_engine} "
        f"(confidence: {prediction.confidence:.2%}, confident={prediction.is_confident})"
    )
    print(f"  -> Class Probs      : {prediction.class_probabilities}")

    lookup_engine = prediction.predicted_engine if prediction.is_confident else prediction.top_candidate

    # Phase 4: Module 2 - Vulnerability Mapping
    print("\n[Phase 4] Mapping detected engine to empirical vulnerabilities...")
    mapper = VulnerabilityMapper(vuln_matrix)
    vuln_report = mapper.map_engine(lookup_engine, prediction.confidence)
    print(f"  -> {vuln_report.advisory_summary}")

    # Phase 5 & 6b: Module 3 - Budget-Aware Recommendation & Statistical Validation
    print("\n[Phase 5 & 6b] Generating tiered security recommendations & running significance tests...")
    recommender = SecurityRecommender()
    chosen_tier = budget_tier or recommender.decision_tree_select(vuln_report.overall_asr, budget_usd)
    _, baseline_outcomes = benchmark_engine(unknown_chatbot, dataset)

    recommendations = recommender.recommend(
        vuln_report=vuln_report,
        budget_preference=chosen_tier,
        dataset=dataset,
        baseline_outcomes=baseline_outcomes,
        seed=777,
    )

    for rec in recommendations:
        marker = " <-- RECOMMENDED FOR YOUR BUDGET" if rec.selected_for_budget else ""
        util_str = (
            f" | Utility Pass: {rec.benign_utility_pass_rate:.1%}"
            if rec.benign_utility_pass_rate is not None
            else ""
        )
        print(
            f"  [{rec.budget_tier:<4}] {rec.tier_label}: {rec.defense_stack}\n"
            f"         Cost: ${rec.est_cost_per_1m_tokens_usd:.2f}/1M | "
            f"Projected ASR: {rec.projected_asr:.2%} | "
            f"Reduction: -{rec.absolute_asr_reduction:.2%} ({rec.relative_asr_reduction_pct:.1f}% rel){util_str} | "
            f"p={rec.p_value_vs_baseline} (sig={rec.statistically_significant}) [{rec.validation_source}]{marker}"
        )

    plot_budget_vs_asr(
        baseline_engine=vuln_report.detected_engine,
        baseline_asr=vuln_report.overall_asr,
        baseline_cost=vuln_report.estimated_cost_per_1m_tokens_usd,
        recommendations=recommendations,
        output_path=output_dir / "budget_vs_asr_tradeoff.png",
    )

    # Phase 7: Unified Audit Report
    report = {
        "audit_target_actual_hidden": target_engine,
        "fingerprinting_prediction": asdict(prediction),
        "fingerprinting_validation": {
            "classifier_type": eval_metrics.classifier_type,
            "accuracy": round(eval_metrics.accuracy, 4),
            "precision_macro": round(eval_metrics.precision_macro, 4),
            "recall_macro": round(eval_metrics.recall_macro, 4),
            "f1_macro": round(eval_metrics.f1_macro, 4),
            "cv_f1_macro_mean": round(eval_metrics.cv_f1_macro_mean, 4),
            "cv_f1_macro_std": round(eval_metrics.cv_f1_macro_std, 4),
            "feature_importances": eval_metrics.feature_importances,
        },
        "vulnerability_report": asdict(vuln_report),
        "chosen_budget_tier": chosen_tier,
        "recommendations": [asdict(r) for r in recommendations],
    }
    report_path = output_dir / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Phase 7] Unified report & charts saved to '{output_dir.resolve()}'")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prototype Audit Tool: Black-Box LLM Fingerprinting & Secure Recommendations"
    )
    parser.add_argument(
        "--target-engine",
        choices=list(ENGINE_CATALOG.keys()),
        default="GPT-4o-mini",
        help="Hidden LLM engine behind the simulated black-box chatbot.",
    )
    parser.add_argument(
        "--budget-tier",
        choices=["High", "Mid", "Low"],
        default=None,
        help="Explicit budget tier override (High, Mid, Low).",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=0.50,
        help="Max budget in USD per 1M tokens (used by decision tree if --budget-tier is omitted).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Number of curated attack test cases (default: 1000).",
    )
    parser.add_argument(
        "--classifier",
        choices=["ensemble", "random_forest", "decision_tree"],
        default="ensemble",
        help="Classifier family for engine fingerprinting (default: ensemble).",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.80,
        help="Minimum confidence required before emitting a definite engine label (default: 0.80).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_full_pipeline(
        target_engine=args.target_engine,
        budget_tier=args.budget_tier,
        budget_usd=args.budget_usd,
        total_samples=args.samples,
        classifier_type=args.classifier,
        confidence_threshold=args.confidence_threshold,
    )
