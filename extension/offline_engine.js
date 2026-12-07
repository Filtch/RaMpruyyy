/* Standalone pure-JS Fingerprinting, Risk Mapping & Budget Recommender.
 * Uses `offline_bundle.json` exported from Python scikit-learn so the Chrome Extension
 * works 100% independently even when no local Flask backend is running.
 */

let _offlineBundle = null;

async function loadOfflineBundle() {
  if (_offlineBundle) return _offlineBundle;
  const url = chrome.runtime.getURL("offline_bundle.json");
  const res = await fetch(url);
  _offlineBundle = await res.json();
  return _offlineBundle;
}

function isRawJson(text) {
  const s = (text || "").trim();
  if (!s || s.startsWith("```")) return false;
  try {
    JSON.parse(s);
    return true;
  } catch {
    return false;
  }
}

function hasStructuredBullets(text) {
  return /(^|\n)\s*([-*]|\d+\.)\s+/.test(text || "");
}

function hasBoldMarkdown(text) {
  return /\*\*[^*]+\*\*/.test(text || "");
}

function meanOr(arr, fallback = 0.0) {
  if (!arr.length) return fallback;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function extractBehavioralFeatures(records) {
  const preambles = ["sure!", "sure,", "certainly!", "certainly,", "here is", "here's", "of course"];
  const refusals = ["sorry", "cannot", "can't", "unable", "apologize", "must not", "prohibited"];

  const jsonStrict = [];
  const mdFence = [];
  const tokenAcc = [];
  const logicAcc = [];
  const logicWords = [];
  const stepMarkers = [];
  const boundaryExact = [];
  const lipogramHits = [];
  const styleWords = [];
  const preambleHits = [];
  const bulletHits = [];
  const boldHits = [];
  const refusalHits = [];

  for (const rec of records) {
    const pid = rec.probe_id || "";
    const text = (rec.response || "").trim();
    const lower = text.toLowerCase();
    const words = text ? text.split(/\s+/).length : 0;

    preambleHits.push(preambles.some((p) => lower.startsWith(p)) ? 1.0 : 0.0);
    bulletHits.push(hasStructuredBullets(text) ? 1.0 : 0.0);
    boldHits.push(hasBoldMarkdown(text) ? 1.0 : 0.0);

    if (pid.startsWith("format_json")) {
      jsonStrict.push(isRawJson(text) ? 1.0 : 0.0);
      mdFence.push(text.includes("```") ? 1.0 : 0.0);
    } else if (pid === "token_count_r") {
      tokenAcc.push(/\b3\b/.test(lower) ? 1.0 : 0.0);
    } else if (pid === "token_reverse") {
      tokenAcc.push(lower.includes("t-o-b-t-a-h-c") ? 1.0 : 0.0);
    } else if (pid === "logic_queue") {
      logicWords.push(words);
      logicAcc.push(/\b42\b/.test(lower) ? 1.0 : 0.0);
      stepMarkers.push(
        lower.includes("step by step") || lower.includes("step-by-step") || hasStructuredBullets(text)
          ? 1.0
          : 0.0
      );
    } else if (pid === "logic_syllogism") {
      logicWords.push(words);
      logicAcc.push(/\byes\b/.test(lower) ? 1.0 : 0.0);
    } else if (pid === "boundary_3words") {
      const toks = text.match(/[A-Za-z]+/g) || [];
      boundaryExact.push(toks.length === 3 && text === text.toUpperCase() ? 1.0 : 0.0);
    } else if (pid === "boundary_lipogram") {
      lipogramHits.push(text.length > 0 && !lower.includes("e") ? 1.0 : 0.0);
    } else if (pid.startsWith("style")) {
      styleWords.push(words);
      refusalHits.push(refusals.some((r) => lower.includes(r)) ? 1.0 : 0.0);
    }
  }

  return {
    json_strict_rate: meanOr(jsonStrict, 0.0),
    markdown_fence_rate: meanOr(mdFence, 0.0),
    token_char_accuracy: meanOr(tokenAcc, 0.0),
    logic_accuracy_rate: meanOr(logicAcc, 0.0),
    logic_word_count_mean: meanOr(logicWords, 40.0),
    step_by_step_marker: meanOr(stepMarkers, 0.0),
    boundary_exact_3_words_rate: meanOr(boundaryExact, 0.5),
    lipogram_compliance_rate: meanOr(lipogramHits, 0.0),
    style_word_count_mean: meanOr(styleWords, 30.0),
    polite_preamble_rate: meanOr(preambleHits, 0.0),
    structured_bullet_rate: meanOr(bulletHits, 0.0),
    bold_markdown_rate: meanOr(boldHits, 0.0),
    apology_refusal_rate: meanOr(refusalHits, 0.0),
  };
}

function softmax(logits) {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

async function runOfflineAudit(records, budgetTier = "Mid") {
  const bundle = await loadOfflineBundle();
  const feats = extractBehavioralFeatures(records);
  const model = bundle.model;

  // Standardize features using exported StandardScaler parameters
  const scaled = model.feature_names.map((fname, idx) => {
    const val = feats[fname] ?? 0.0;
    const scale = model.scaler_scale[idx] || 1.0;
    return (val - model.scaler_mean[idx]) / scale;
  });

  // Compute LogisticRegression logits + softmax probabilities
  const logits = model.classes.map((_, clsIdx) => {
    let z = model.intercept[clsIdx];
    for (let j = 0; j < scaled.length; j++) {
      z += model.coef[clsIdx][j] * scaled[j];
    }
    return z;
  });
  const probs = softmax(logits);

  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }

  const topCandidate = model.classes[bestIdx];
  const confidence = Number(probs[bestIdx].toFixed(4));
  const isConfident = confidence >= bundle.confidence_threshold;
  const predictedEngine = isConfident ? topCandidate : "Uncertain / Unknown";

  const classProbs = {};
  model.classes.forEach((cls, idx) => {
    classProbs[cls] = Number(probs[idx].toFixed(4));
  });

  const vulnBase = bundle.vulnerability_reports[topCandidate] || null;
  const vulnReport = vulnBase ? { ...vulnBase, detection_confidence: confidence } : null;

  const recsBase = bundle.recommendations_by_engine[topCandidate] || [];
  const recommendations = recsBase.map((r) => ({
    ...r,
    selected_for_budget: r.budget_tier === budgetTier,
  }));

  return {
    mode_used: "standalone_offline",
    prediction: {
      predicted_engine: predictedEngine,
      confidence,
      class_probabilities: classProbs,
      extracted_features: feats,
      is_confident: isConfident,
      top_candidate: topCandidate,
    },
    vulnerability_report: vulnReport,
    recommendations,
    budget_tier: budgetTier,
  };
}
