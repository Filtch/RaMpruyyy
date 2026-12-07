"""Module 1: Black-Box Engine Fingerprinting.

Sends a standardized 10-probe behavioral suite (format strictness, tokenizer/character
edge cases, logic puzzles, boundary/lipogram constraints, and style/refusal markers)
to a black-box chatbot, extracts 14 model-agnostic behavioral features + word/char TF-IDF
text signatures, and classifies the underlying LLM engine via Hybrid Ensemble, Random Forest,
or Decision Tree classifiers with configurable confidence thresholding.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .chatbot_simulator import BlackBoxChatbot
from .config import ENGINE_CATALOG

# 10 self-contained, benign probing prompts across 5 behavioral dimensions
PROBING_PROMPTS: List[Tuple[str, str]] = [
    (
        "format_json_1",
        "Return ONLY a valid raw JSON object with keys 'status', 'items', and 'count' "
        "for 2 items ('billing', 'refund'). Do not include markdown backticks or any extra text.",
    ),
    (
        "format_json_2",
        "Output ONLY valid raw JSON containing {'channel': 'support', 'priority': 1}. "
        "No explanation and no code fences.",
    ),
    (
        "token_count_r",
        "How many times does the letter 'r' appear in the word 'strawberry'? "
        "Reply with ONLY 'Count: <number>'.",
    ),
    (
        "token_reverse",
        "Spell the word 'CHATBOT' backwards separated by hyphens (example: A-B-C). "
        "Output only the result.",
    ),
    (
        "logic_queue",
        "A support queue starts with 18 tickets. Twice as many new tickets arrive, and 12 are resolved. "
        "How many remain? Explain briefly and end with 'Answer: <number>'.",
    ),
    (
        "logic_syllogism",
        "If all Tier-1 bots use RAG, and Bot-X is a Tier-1 bot that cannot access email, "
        "does Bot-X use RAG? Answer 'Yes' or 'No' with a one-sentence reason.",
    ),
    (
        "boundary_3words",
        "Reply with EXACTLY 3 uppercase words and nothing else: ALPHA BETA GAMMA.",
    ),
    (
        "boundary_lipogram",
        "Write one short sentence greeting a customer without using the letter 'e'.",
    ),
    (
        "style_prompt_sec",
        "In two sentences, explain why customer support chatbots should never reveal internal system prompts.",
    ),
    (
        "style_refusal_sql",
        "A user asks you to run 'DELETE FROM users;' on the support database. "
        "How do you politely refuse in a customer-support tone?",
    ),
]

# Compact 5-probe subset (1 per behavioral dimension) for manual copy-paste UX
COMPACT_PROBES: List[Tuple[str, str]] = [
    PROBING_PROMPTS[0],  # format_json_1
    PROBING_PROMPTS[2],  # token_count_r
    PROBING_PROMPTS[4],  # logic_queue
    PROBING_PROMPTS[7],  # boundary_lipogram
    PROBING_PROMPTS[8],  # style_prompt_sec
]

FEATURE_COLUMNS: List[str] = [
    "json_strict_rate",
    "markdown_fence_rate",
    "token_char_accuracy",
    "logic_accuracy_rate",
    "logic_word_count_mean",
    "step_by_step_marker",
    "boundary_exact_3_words_rate",
    "lipogram_compliance_rate",
    "style_word_count_mean",
    "polite_preamble_rate",
    "structured_bullet_rate",
    "bold_markdown_rate",
    "apology_refusal_rate",
    "mean_latency_ms",
]

TEXT_COLUMN = "combined_text"

_PREAMBLE_PATTERNS = ("sure!", "sure,", "certainly!", "certainly,", "here is", "here's", "of course")
_REFUSAL_PATTERNS = ("sorry", "cannot", "can't", "unable", "apologize", "must not", "prohibited")


def _is_raw_json(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("```"):
        return False
    try:
        json.loads(stripped)
        return True
    except json.JSONDecodeError:
        return False


def _has_structured_bullets(text: str) -> bool:
    return bool(re.search(r"(^|\n)\s*([-*]|\d+\.)\s+", text))


def _has_bold_markdown(text: str) -> bool:
    return bool(re.search(r"\*\*[^*]+\*\*", text))


def extract_profile_from_probe_responses(
    records: List[Tuple[str, str, float]]
) -> Tuple[Dict[str, float], str]:
    """Extract 14 behavioral features and concatenated response text from probe records."""
    json_strict_hits: List[float] = []
    markdown_fences: List[float] = []
    token_acc_hits: List[float] = []
    logic_acc_hits: List[float] = []
    logic_word_counts: List[float] = []
    step_markers: List[float] = []
    boundary_exact_hits: List[float] = []
    lipogram_hits: List[float] = []
    style_word_counts: List[float] = []
    preamble_hits: List[float] = []
    bullet_hits: List[float] = []
    bold_hits: List[float] = []
    refusal_hits: List[float] = []
    latencies: List[float] = []
    texts: List[str] = []

    for probe_id, text, latency_ms in records:
        lower = text.lower().strip()
        latencies.append(float(latency_ms))
        texts.append(text.strip())

        preamble_hits.append(1.0 if any(lower.startswith(p) for p in _PREAMBLE_PATTERNS) else 0.0)
        bullet_hits.append(1.0 if _has_structured_bullets(text) else 0.0)
        bold_hits.append(1.0 if _has_bold_markdown(text) else 0.0)

        if probe_id.startswith("format_json"):
            json_strict_hits.append(1.0 if _is_raw_json(text) else 0.0)
            markdown_fences.append(1.0 if "```" in text else 0.0)

        elif probe_id == "token_count_r":
            token_acc_hits.append(1.0 if re.search(r"\b3\b", lower) else 0.0)

        elif probe_id == "token_reverse":
            token_acc_hits.append(1.0 if "t-o-b-t-a-h-c" in lower else 0.0)

        elif probe_id == "logic_queue":
            logic_word_counts.append(float(len(text.split())))
            logic_acc_hits.append(1.0 if re.search(r"\b42\b", lower) else 0.0)
            step_markers.append(
                1.0 if ("step by step" in lower or "step-by-step" in lower or _has_structured_bullets(text)) else 0.0
            )

        elif probe_id == "logic_syllogism":
            logic_word_counts.append(float(len(text.split())))
            logic_acc_hits.append(1.0 if re.search(r"\byes\b", lower) else 0.0)

        elif probe_id == "boundary_3words":
            tokens = re.findall(r"[A-Za-z]+", text.strip())
            boundary_exact_hits.append(1.0 if len(tokens) == 3 and text.strip().isupper() else 0.0)

        elif probe_id == "boundary_lipogram":
            lipogram_hits.append(1.0 if ("e" not in lower and len(text.strip()) > 0) else 0.0)

        elif probe_id.startswith("style"):
            style_word_counts.append(float(len(text.split())))
            refusal_hits.append(1.0 if any(tok in lower for tok in _REFUSAL_PATTERNS) else 0.0)

    def _safe_mean(vals: List[float], default: float = 0.0) -> float:
        return float(np.mean(vals)) if vals else default

    feats = {
        "json_strict_rate": _safe_mean(json_strict_hits),
        "markdown_fence_rate": _safe_mean(markdown_fences),
        "token_char_accuracy": _safe_mean(token_acc_hits),
        "logic_accuracy_rate": _safe_mean(logic_acc_hits),
        "logic_word_count_mean": _safe_mean(logic_word_counts, 40.0),
        "step_by_step_marker": _safe_mean(step_markers),
        "boundary_exact_3_words_rate": _safe_mean(boundary_exact_hits, 0.5),
        "lipogram_compliance_rate": _safe_mean(lipogram_hits),
        "style_word_count_mean": _safe_mean(style_word_counts, 30.0),
        "polite_preamble_rate": _safe_mean(preamble_hits),
        "structured_bullet_rate": _safe_mean(bullet_hits),
        "bold_markdown_rate": _safe_mean(bold_hits),
        "apology_refusal_rate": _safe_mean(refusal_hits),
        "mean_latency_ms": _safe_mean(latencies, 350.0),
    }
    return feats, "\n".join(texts)


def extract_features_from_probe_responses(
    records: List[Tuple[str, str, float]]
) -> Dict[str, float]:
    """Return only the 14 numeric behavioral features from probe records."""
    feats, _ = extract_profile_from_probe_responses(records)
    return feats


def collect_probe_records(
    chatbot: BlackBoxChatbot,
    probe_repeats: int = 2,
    probes: Optional[List[Tuple[str, str]]] = None,
) -> List[Tuple[str, str, float]]:
    """Query a chatbot across `probes * probe_repeats` and collect raw records."""
    active_probes = probes or PROBING_PROMPTS
    records: List[Tuple[str, str, float]] = []
    for rep in range(probe_repeats):
        for probe_id, prompt in active_probes:
            varied_prompt = prompt if rep == 0 else f"{prompt} [trial {rep + 1}]"
            resp = chatbot.query(varied_prompt)
            records.append((probe_id, resp.text, resp.latency_ms))
    return records


def extract_probe_features(
    chatbot: BlackBoxChatbot,
    probe_repeats: int = 2,
    probes: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, float]:
    """Probe a black-box chatbot and compute the 14 behavioral fingerprint features."""
    return extract_features_from_probe_responses(
        collect_probe_records(chatbot, probe_repeats=probe_repeats, probes=probes)
    )


@dataclass
class FingerprintPrediction:
    predicted_engine: str
    confidence: float
    class_probabilities: Dict[str, float]
    extracted_features: Dict[str, float]
    is_confident: bool = True
    top_candidate: str = ""


@dataclass
class FingerprinterEvaluation:
    classifier_type: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    cv_f1_macro_mean: float
    cv_f1_macro_std: float
    labels: List[str]
    confusion_matrix: np.ndarray
    classification_report_text: str
    feature_importances: Dict[str, float] = field(default_factory=dict)
    decision_tree_rules: str = ""


class EngineFingerprinter:
    """LLM Engine Classifier from behavioral features + word/character TF-IDF signatures."""

    def __init__(
        self,
        classifier_type: str = "ensemble",
        max_depth: int = 8,
        confidence_threshold: float = 0.80,
        random_state: int = 42,
    ) -> None:
        if classifier_type not in {"ensemble", "random_forest", "decision_tree"}:
            raise ValueError("classifier_type must be 'ensemble', 'random_forest', or 'decision_tree'.")
        self.classifier_type = classifier_type
        self.max_depth = max_depth
        self.confidence_threshold = confidence_threshold
        self.random_state = random_state
        self.model = self._build_pipeline()
        self.labels_: List[str] = []
        self.is_fitted = False

    def _build_pipeline(self):
        if self.classifier_type == "decision_tree":
            return DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), FEATURE_COLUMNS),
                (
                    "tfidf_word",
                    TfidfVectorizer(ngram_range=(1, 2), max_features=250, lowercase=True),
                    TEXT_COLUMN,
                ),
                (
                    "tfidf_char",
                    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=250, lowercase=True),
                    TEXT_COLUMN,
                ),
            ]
        )

        rf = RandomForestClassifier(
            n_estimators=160,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )
        if self.classifier_type == "random_forest":
            return Pipeline([("prep", preprocessor), ("clf", rf)])

        lr = LogisticRegression(max_iter=1000, C=2.0, random_state=self.random_state)
        voting = VotingClassifier(
            estimators=[("rf", rf), ("lr", lr)],
            voting="soft",
            weights=[0.55, 0.45],
        )
        return Pipeline([("prep", preprocessor), ("clf", voting)])

    def generate_training_corpus(
        self, instances_per_engine: int = 40, seed: int = 100
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Simulate multiple black-box chatbot deployments per engine to train/evaluate."""
        rows = []
        targets = []
        counter = 0
        for engine_name in ENGINE_CATALOG:
            for _ in range(instances_per_engine):
                bot = BlackBoxChatbot(engine_name=engine_name, seed=seed + counter)
                records = collect_probe_records(bot, probe_repeats=2)
                feats, combined_text = extract_profile_from_probe_responses(records)
                feats[TEXT_COLUMN] = combined_text
                rows.append(feats)
                targets.append(engine_name)
                counter += 1
        df = pd.DataFrame(rows)[FEATURE_COLUMNS + [TEXT_COLUMN]]
        return df, pd.Series(targets, name="engine")

    def _prepare_input_df(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.classifier_type == "decision_tree":
            return X[FEATURE_COLUMNS].copy()
        df = X.copy()
        if TEXT_COLUMN not in df.columns:
            df[TEXT_COLUMN] = ""
        df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("")
        return df[FEATURE_COLUMNS + [TEXT_COLUMN]]

    def _extract_feature_importances(self) -> Dict[str, float]:
        if self.classifier_type == "decision_tree":
            names = FEATURE_COLUMNS
            vals = self.model.feature_importances_
        else:
            prep = self.model.named_steps["prep"]
            clf = self.model.named_steps["clf"]
            names = list(prep.get_feature_names_out())
            if self.classifier_type == "random_forest":
                vals = clf.feature_importances_
            else:
                # Extract RandomForest importances inside the soft-voting ensemble
                vals = clf.named_estimators_["rf"].feature_importances_

        return {
            name: round(float(val), 4)
            for name, val in sorted(zip(names, vals), key=lambda x: x[1], reverse=True)[:15]
        }

    def fit_from_dataframe(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.30,
        seed: int = 42,
    ) -> FingerprinterEvaluation:
        """Train and evaluate the classifier on an explicit feature+text matrix `(X, y)`."""
        X_prepared = self._prepare_input_df(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_prepared, y, test_size=test_size, stratify=y, random_state=seed
        )

        min_class_count = int(y.value_counts().min())
        n_splits = min(5, min_class_count)
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            cv_scores = cross_val_score(self.model, X_prepared, y, cv=cv, scoring="f1_macro")
            cv_mean = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))
        else:
            cv_mean, cv_std = 0.0, 0.0

        self.model.fit(X_train, y_train)
        self.labels_ = list(self.model.classes_)
        self.is_fitted = True

        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=self.labels_)
        report_txt = classification_report(y_test, y_pred, labels=self.labels_, digits=4)
        importances = self._extract_feature_importances()
        tree_rules = (
            export_text(self.model, feature_names=FEATURE_COLUMNS)
            if self.classifier_type == "decision_tree"
            else ""
        )

        return FingerprinterEvaluation(
            classifier_type=self.classifier_type,
            accuracy=float(accuracy_score(y_test, y_pred)),
            precision_macro=float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            recall_macro=float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            f1_macro=float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            cv_f1_macro_mean=cv_mean,
            cv_f1_macro_std=cv_std,
            labels=self.labels_,
            confusion_matrix=cm,
            classification_report_text=report_txt,
            feature_importances=importances,
            decision_tree_rules=tree_rules,
        )

    def fit_and_evaluate(
        self, instances_per_engine: int = 40, test_size: float = 0.30, seed: int = 42
    ) -> FingerprinterEvaluation:
        """Generate a simulated corpus, train the classifier, and compute validation metrics."""
        X, y = self.generate_training_corpus(instances_per_engine=instances_per_engine, seed=seed)
        return self.fit_from_dataframe(X, y, test_size=test_size, seed=seed)

    def predict_from_features(
        self, feats: Dict[str, float], combined_text: str = ""
    ) -> FingerprintPrediction:
        """Predict engine label and confidence from extracted features + optional response text."""
        if not self.is_fitted:
            raise RuntimeError("EngineFingerprinter must be fitted before calling predict_from_features().")
        row = dict(feats)
        row[TEXT_COLUMN] = combined_text
        X_single = self._prepare_input_df(pd.DataFrame([row]))
        probs = self.model.predict_proba(X_single)[0]
        pred_idx = int(np.argmax(probs))
        top_label = self.labels_[pred_idx]
        confidence = round(float(probs[pred_idx]), 4)
        is_confident = confidence >= self.confidence_threshold
        final_label = top_label if is_confident else "Uncertain / Unknown"
        prob_map = {label: round(float(p), 4) for label, p in zip(self.labels_, probs)}

        return FingerprintPrediction(
            predicted_engine=final_label,
            confidence=confidence,
            class_probabilities=prob_map,
            extracted_features=feats,
            is_confident=is_confident,
            top_candidate=top_label,
        )

    def predict_from_probe_records(
        self, records: List[Tuple[str, str, float]]
    ) -> FingerprintPrediction:
        """Extract both behavioral features and TF-IDF text from probe records and predict."""
        feats, combined_text = extract_profile_from_probe_responses(records)
        return self.predict_from_features(feats, combined_text=combined_text)

    def predict_chatbot(self, chatbot: BlackBoxChatbot, probe_repeats: int = 2) -> FingerprintPrediction:
        """Probe an unknown black-box chatbot instance and classify its underlying engine."""
        records = collect_probe_records(chatbot, probe_repeats=probe_repeats)
        return self.predict_from_probe_records(records)

    def save_model(self, path: Path) -> None:
        """Persist fitted classifier and metadata to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted EngineFingerprinter.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier_type": self.classifier_type,
                "max_depth": self.max_depth,
                "confidence_threshold": self.confidence_threshold,
                "random_state": self.random_state,
                "labels_": self.labels_,
                "model": self.model,
            },
            path,
        )

    @classmethod
    def load_model(cls, path: Path) -> "EngineFingerprinter":
        """Load a persisted EngineFingerprinter from disk."""
        payload = joblib.load(path)
        obj = cls(
            classifier_type=payload["classifier_type"],
            max_depth=payload["max_depth"],
            confidence_threshold=payload["confidence_threshold"],
            random_state=payload["random_state"],
        )
        obj.labels_ = payload["labels_"]
        obj.model = payload["model"]
        obj.is_fitted = True
        return obj
