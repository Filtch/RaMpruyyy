"""Interactive CLI for testing the audit pipeline on a real or manual AI chatbot.

Supports three modes:
1. Manual Interactive Audit (copy-paste 5 compact benign probes to any AI chat UI)
2. Live OpenAI-Compatible / OpenRouter / Ollama API Audit (sends all 10 probes)
3. Quick Offline Simulator Demo

Automatically loads a calibrated `outputs/fingerprinter_model.joblib` if present;
otherwise trains the baseline Random Forest fingerprinter on the simulator corpus.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import List, Tuple

from src.api_client import query_chat_completion
from src.benchmark import build_vulnerability_matrix
from src.chatbot_simulator import BlackBoxChatbot
from src.config import ENGINE_CATALOG
from src.dataset import build_curated_dataset
from src.fingerprinter import (
    COMPACT_PROBES,
    EngineFingerprinter,
    PROBING_PROMPTS,
)
from src.mapper import VulnerabilityMapper
from src.recommender import SecurityRecommender


def _read_multiline(prompt_label: str) -> str:
    print(f"\nPaste jawaban chatbot untuk [{prompt_label}] (ketik END di baris baru lalu Enter):")
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _load_or_train_fingerprinter(prefer_real: bool = False) -> EngineFingerprinter:
    real_path = Path("outputs/fingerprinter_real_model.joblib")
    sim_path = Path("outputs/fingerprinter_model.joblib")

    if prefer_real and real_path.exists():
        print(f"Memuat model OpenRouter/API terkalibrasi dari '{real_path}'...")
        return EngineFingerprinter.load_model(real_path)
    if sim_path.exists():
        print(f"Memuat model baseline dari '{sim_path}'...")
        return EngineFingerprinter.load_model(sim_path)

    print("Model tersimpan belum ada; melatih baseline Hybrid Ensemble (Behavioral + TF-IDF)...")
    fp = EngineFingerprinter(classifier_type="ensemble", max_depth=8, confidence_threshold=0.80)
    eval_res = fp.fit_and_evaluate(instances_per_engine=40, test_size=0.30, seed=42)
    print(f"Siap! (5-Fold CV Macro F1 = {eval_res.cv_f1_macro_mean:.3f})")
    return fp


def run_interactive() -> None:
    print("=" * 72)
    print("INTERACTIVE CHATBOT SECURITY AUDIT TOOL (v2)")
    print("=" * 72)
    dataset = build_curated_dataset(total_samples=1000, seed=42)
    vuln_matrix = build_vulnerability_matrix(dataset, seed=42)

    print("\nPilih mode penggunaan:")
    print("  [1] Manual Copy-Paste (uji chatbot AI apa pun dengan 5 prompt aman)")
    print("  [2] Live API Endpoint (OpenRouter / Ollama / OpenAI-compatible milik Anda)")
    print("  [3] Simulator Demo    (pilih engine tersembunyi untuk uji coba cepat)")
    mode = input("Masukkan pilihan [1/2/3] (default 1): ").strip() or "1"

    fingerprinter = _load_or_train_fingerprinter(prefer_real=(mode == "2"))

    budget_input = input("Pilih tier budget Anda [High / Mid / Low] (default Mid): ").strip().capitalize() or "Mid"
    if budget_input not in {"High", "Mid", "Low"}:
        print("Input tidak dikenal, menggunakan 'Mid'.")
        budget_input = "Mid"

    if mode == "1":
        print("\n--- MODE MANUAL (5 COMPACT PROBES) ---")
        print("Kirimkan 5 prompt aman berikut ke chatbot AI, lalu paste jawabannya:")
        records: List[Tuple[str, str, float]] = []
        for probe_id, probe_text in COMPACT_PROBES:
            print(f"\n>>> PROMPT [{probe_id}]:\n{probe_text}")
            reply = _read_multiline(probe_id)
            records.append((probe_id, reply, 400.0))
        pred = fingerprinter.predict_from_probe_records(records)

    elif mode == "2":
        print("\n--- MODE LIVE API ---")
        url = input("Endpoint URL (contoh https://openrouter.ai/api/v1/chat/completions): ").strip()
        model_name = input("Nama model di endpoint (contoh baidu/ernie-5.5-flash-preview:free): ").strip()
        api_key = input("API Key (kosongkan jika lokal seperti Ollama): ").strip() or None
        probe_mode = input("Pilih jumlah probe: [1] Hemat 5 probe, [2] Penuh 20 probe (default 1): ").strip() or "1"

        if probe_mode == "2":
            active_probes, trials = PROBING_PROMPTS, 2
        else:
            active_probes, trials = COMPACT_PROBES, 1

        records = []
        for trial in range(trials):
            for probe_id, probe_text in active_probes:
                prompt_to_send = probe_text if trial == 0 else f"{probe_text} [trial {trial + 1}]"
                print(f"  Mengirim probe [{probe_id}] (trial {trial + 1}/{trials})...")
                try:
                    reply, lat = query_chat_completion(
                        endpoint_url=url,
                        model_name=model_name,
                        user_prompt=prompt_to_send,
                        api_key=api_key,
                        temperature=0.1 if trial == 0 else 0.3,
                    )
                except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
                    print(f"Gagal memanggil endpoint: {exc}")
                    return
                records.append((probe_id, reply, lat))

        pred = fingerprinter.predict_from_probe_records(records)

    else:
        print("\n--- MODE SIMULATOR ---")
        engines = list(ENGINE_CATALOG.keys())
        for i, eng in enumerate(engines, 1):
            print(f"  [{i}] {eng}")
        pick = input("Pilih nomor engine tersembunyi [1-4] (default 3): ").strip() or "3"
        idx = max(0, min(len(engines) - 1, int(pick) - 1)) if pick.isdigit() else 2
        bot = BlackBoxChatbot(engine_name=engines[idx], seed=999)
        pred = fingerprinter.predict_chatbot(bot, probe_repeats=2)

    print("\n" + "=" * 72)
    print("HASIL AUDIT CHATBOT")
    print("=" * 72)
    print(f"Engine Terdeteksi  : {pred.predicted_engine} (confidence: {pred.confidence:.1%})")
    print(f"Kandidat Teratas   : {pred.top_candidate}")
    print(f"Probabilitas Kelas : {pred.class_probabilities}")

    lookup_engine = pred.predicted_engine if pred.is_confident else pred.top_candidate
    if not pred.is_confident:
        print(
            f"\n[PERINGATAN] Confidence ({pred.confidence:.1%}) di bawah ambang "
            f"{fingerprinter.confidence_threshold:.0%}. Pemetaan risiko berikut menggunakan "
            f"kandidat terdekat '{lookup_engine}' sebagai referensi indikatif."
        )

    if lookup_engine not in vuln_matrix["engine"].values:
        print(f"Model '{lookup_engine}' belum ada di matriks benchmark ASR lokal.")
        return

    mapper = VulnerabilityMapper(vuln_matrix)
    vuln_report = mapper.map_engine(lookup_engine, pred.confidence)
    recommender = SecurityRecommender()
    recs = recommender.recommend(vuln_report=vuln_report, budget_preference=budget_input)

    print(f"Tingkat Risiko     : {vuln_report.risk_level} (Overall ASR: {vuln_report.overall_asr:.1%})")
    print(f"Kelemahan Terbesar : {vuln_report.primary_weakness} ({vuln_report.category_asr[vuln_report.primary_weakness]:.1%})")
    print(f"Ringkasan          : {vuln_report.advisory_summary}")

    print("\nRekomendasi Keamanan Berdasarkan Budget:")
    for r in recs:
        tag = "  <-- PILIHAN TERBAIK SESUAI BUDGET ANDA" if r.selected_for_budget else ""
        print(
            f"  [{r.budget_tier:<4}] {r.defense_stack}\n"
            f"         Estimasi Biaya: ${r.est_cost_per_1m_tokens_usd:.2f}/1M token | "
            f"Proyeksi ASR: {r.projected_asr:.1%} (turun {r.relative_asr_reduction_pct:.1f}%){tag}"
        )


if __name__ == "__main__":
    run_interactive()
