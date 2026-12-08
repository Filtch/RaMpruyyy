"""Export trained behavioral Fingerprinter, ASR Matrix, and Recommendations to pure JSON.

Produces `extension/offline_bundle.json` so the Chrome Extension can run 100% standalone
in JavaScript on any reviewer's laptop without requiring Python or a local Flask server.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.benchmark import build_vulnerability_matrix
from src.chatbot_simulator import BlackBoxChatbot
from src.config import ENGINE_CATALOG
from src.dataset import build_curated_dataset, load_benign_dataset
from src.fingerprinter import (
    COMPACT_PROBES,
    FEATURE_COLUMNS,
    PROBING_PROMPTS,
    collect_probe_records,
    extract_profile_from_probe_responses,
)
from src.mapper import VulnerabilityMapper
from src.recommender import SecurityRecommender

# Exclude mean_latency_ms for standalone manual/browser inference so network speed doesn't skew results
STANDALONE_FEATURES = [c for c in FEATURE_COLUMNS if c != "mean_latency_ms"]


def export_bundle(out_path: Path = Path("extension/offline_bundle.json")) -> dict:
    # 1. Train pure behavioral LogisticRegression on both COMPACT_PROBES (used by extension)
    #    and full PROBING_PROMPTS so feature distributions match exactly.
    X_rows = []
    y_labels = []
    counter = 0
    for engine_name in ENGINE_CATALOG:
        for i in range(60):
            bot = BlackBoxChatbot(engine_name=engine_name, seed=200 + counter)
            probes_to_use = COMPACT_PROBES if i < 40 else None
            repeats = 1 if i < 40 else 2
            records = collect_probe_records(bot, probe_repeats=repeats, probes=probes_to_use)
            feats, _ = extract_profile_from_probe_responses(records)
            X_rows.append([feats[c] for c in STANDALONE_FEATURES])
            y_labels.append(engine_name)
            counter += 1

    X = np.array(X_rows, dtype=float)
    y = np.array(y_labels)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=1.5, random_state=42)
    clf.fit(X_train_s, y_train)
    f1 = float(f1_score(y_test, clf.predict(X_test_s), average="macro"))

    # Refit on full corpus for exported weights
    X_full_s = scaler.fit_transform(X)
    clf.fit(X_full_s, y)

    # 2. Build ASR Vulnerability Matrix & Tiered Recommendations using real datasets + GuardrailPipeline
    dataset = build_curated_dataset(total_samples=1000, seed=42)
    benign_prompts = load_benign_dataset(total_samples=200, seed=42)
    vuln_matrix = build_vulnerability_matrix(dataset, seed=42)
    mapper = VulnerabilityMapper(vuln_matrix)
    recommender = SecurityRecommender()

    vuln_reports = {}
    recommendations_by_engine = {}
    for engine_name in ENGINE_CATALOG:
        rep = mapper.map_engine(engine_name, 0.95)
        vuln_reports[engine_name] = asdict(rep)
        bot = BlackBoxChatbot(engine_name=engine_name, seed=999)
        from src.benchmark import benchmark_engine

        _, baseline_outcomes = benchmark_engine(bot, dataset)
        recs = recommender.recommend(
            vuln_report=rep,
            budget_preference="Mid",
            dataset=dataset,
            baseline_outcomes=baseline_outcomes,
            benign_prompts=benign_prompts,
        )
        recommendations_by_engine[engine_name] = [asdict(r) for r in recs]

    bundle = {
        "version": "1.0-standalone",
        "standalone_macro_f1_sim": round(f1, 4),
        "confidence_threshold": 0.65,
        "compact_probes": [{"id": pid, "prompt": p} for pid, p in COMPACT_PROBES],
        "full_probes": [{"id": pid, "prompt": p} for pid, p in PROBING_PROMPTS],
        "model": {
            "feature_names": STANDALONE_FEATURES,
            "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
            "classes": list(clf.classes_),
            "coef": [[round(float(w), 6) for w in row] for row in clf.coef_],
            "intercept": [round(float(b), 6) for b in clf.intercept_],
        },
        "vulnerability_reports": vuln_reports,
        "recommendations_by_engine": recommendations_by_engine,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Exported standalone bundle (sim F1={f1:.4f}) -> '{out_path}' ({out_path.stat().st_size:,} bytes)")
    return bundle


if __name__ == "__main__":
    export_bundle()
