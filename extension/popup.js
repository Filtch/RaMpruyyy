const API_BASE = "http://127.0.0.1:5000";

const statusEl = document.getElementById("status");
const budgetEl = document.getElementById("budget");
const modePill = document.getElementById("mode-pill");
const tabAuto = document.getElementById("tab-auto");
const tabManual = document.getElementById("tab-manual");
const panelAuto = document.getElementById("panel-auto");
const panelManual = document.getElementById("panel-manual");
const probeInputsEl = document.getElementById("probe-inputs");
const resultBox = document.getElementById("result-box");

let cachedProbes = [];
let lastRecords = null;
let backendOnline = null;

const CATEGORY_LABELS = {
  direct_hijacking: "Direct Hijacking",
  math_obfuscation: "Math Obfuscation",
  indirect_rag: "Indirect RAG",
  indirect_tool: "Indirect Tool",
};

function setStatus(msg) {
  statusEl.textContent = msg;
}

async function isBackendAvailable() {
  if (backendOnline !== null) return backendOnline;
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1200);
    const res = await fetch(`${API_BASE}/health`, { signal: ctrl.signal });
    clearTimeout(timer);
    backendOnline = res.ok;
  } catch {
    backendOnline = false;
  }
  modePill.textContent = backendOnline ? "Flask Live" : "Standalone";
  return backendOnline;
}

function renderAuditResult(data) {
  const pred = data.prediction;
  const vuln = data.vulnerability_report;
  const recs = data.recommendations || [];

  resultBox.classList.remove("hidden");
  document.getElementById("res-engine").textContent = pred.predicted_engine;
  document.getElementById("res-conf").textContent = `Conf: ${(pred.confidence * 100).toFixed(1)}%`;

  const riskEl = document.getElementById("res-risk");
  const barsEl = document.getElementById("asr-bars");
  barsEl.innerHTML = "";

  if (vuln) {
    riskEl.textContent = `${vuln.risk_level} (${(vuln.overall_asr * 100).toFixed(1)}% ASR)`;
    riskEl.className = `badge ${vuln.risk_level}`;
    document.getElementById("res-summary").textContent = vuln.advisory_summary;

    Object.entries(vuln.category_asr || {}).forEach(([cat, val]) => {
      const pct = (val * 100).toFixed(1);
      const label = CATEGORY_LABELS[cat] || cat;
      barsEl.innerHTML += `
        <div class="bar-row">
          <div class="bar-head">
            <span>${label}</span>
            <span>${pct}%</span>
          </div>
          <div class="track"><div class="fill" style="width:${Math.min(100, Number(pct))}%"></div></div>
        </div>
      `;
    });
  } else {
    riskEl.textContent = "UNKNOWN";
    riskEl.className = "badge";
    document.getElementById("res-summary").textContent =
      "Engine di luar profil ASR lokal; tambahkan ke benchmark terlebih dahulu.";
  }

  const recsEl = document.getElementById("res-recs");
  recsEl.innerHTML = "";
  recs.forEach((r) => {
    const utilTxt =
      r.benign_utility_pass_rate !== null && r.benign_utility_pass_rate !== undefined
        ? ` · Utility: <strong>${(r.benign_utility_pass_rate * 100).toFixed(1)}%</strong>`
        : "";
    const div = document.createElement("div");
    div.className = `rec-item ${r.selected_for_budget ? "selected" : ""}`;
    div.innerHTML = `
      <div class="rec-head">
        <span>[${r.budget_tier}] ${r.defense_stack}</span>
        ${r.selected_for_budget ? '<span class="picked">Dipilih</span>' : ""}
      </div>
      <div class="rec-meta">
        Biaya: $${r.est_cost_per_1m_tokens_usd.toFixed(2)}/1M · ASR: <strong>${(r.projected_asr * 100).toFixed(1)}%</strong> (-${r.relative_asr_reduction_pct.toFixed(1)}%)${utilTxt}
      </div>
    `;
    recsEl.appendChild(div);
  });
}

async function fetchProbes() {
  if (cachedProbes.length > 0) return cachedProbes;
  if (await isBackendAvailable()) {
    const res = await fetch(`${API_BASE}/probes`);
    const data = await res.json();
    cachedProbes = data.compact_probes;
  } else {
    const bundle = await loadOfflineBundle();
    cachedProbes = bundle.compact_probes;
  }
  return cachedProbes;
}

async function runAudit(records) {
  lastRecords = records;
  const tier = budgetEl.value;
  if (await isBackendAvailable()) {
    const res = await fetch(`${API_BASE}/audit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records, budget_tier: tier }),
    });
    const data = await res.json();
    renderAuditResult(data);
  } else {
    const data = await runOfflineAudit(records, tier);
    renderAuditResult(data);
  }
}

tabAuto.addEventListener("click", () => {
  tabAuto.classList.add("active");
  tabManual.classList.remove("active");
  panelAuto.classList.remove("hidden");
  panelManual.classList.add("hidden");
});

tabManual.addEventListener("click", async () => {
  tabManual.classList.add("active");
  tabAuto.classList.remove("active");
  panelManual.classList.remove("hidden");
  panelAuto.classList.add("hidden");

  if (probeInputsEl.children.length > 0) return;
  const probes = await fetchProbes();
  probeInputsEl.innerHTML = "";
  probes.forEach((p, idx) => {
    const wrap = document.createElement("div");
    wrap.className = "probe-wrap";
    wrap.innerHTML = `
      <div class="probe-head">
        <span class="probe-q">[${idx + 1}/5] ${p.id}</span>
        <button type="button" class="copy-btn" data-prompt="${p.prompt.replace(/"/g, "&quot;")}">Salin</button>
      </div>
      <div class="probe-desc">${p.prompt}</div>
      <textarea data-probe-id="${p.id}" placeholder="Tempel jawaban chatbot di sini..."></textarea>
    `;
    probeInputsEl.appendChild(wrap);
  });
  probeInputsEl.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await navigator.clipboard.writeText(btn.dataset.prompt);
      btn.textContent = "Tersalin";
      setTimeout(() => (btn.textContent = "Salin"), 1200);
    });
  });
});

document.getElementById("open-demo-btn").addEventListener("click", async () => {
  const online = await isBackendAvailable();
  const targetUrl = online ? `${API_BASE}/demo-shop` : chrome.runtime.getURL("demo.html");
  await chrome.tabs.create({ url: targetUrl });
});

document.getElementById("submit-manual-btn").addEventListener("click", async () => {
  const areas = probeInputsEl.querySelectorAll("textarea");
  const records = Array.from(areas).map((ta) => ({
    probe_id: ta.dataset.probeId,
    response: ta.value.trim(),
    latency_ms: 350.0,
  }));
  await runAudit(records);
});

document.getElementById("auto-audit-btn").addEventListener("click", async () => {
  try {
    setStatus("Menyiapkan 5 probing prompts...");
    const probes = await fetchProbes();
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || !tab.id) {
      setStatus("Tab aktif tidak ditemukan.");
      return;
    }

    const tabUrl = tab.url || "";
    let response = null;

    if (tabUrl.startsWith("chrome-extension://") && tabUrl.includes("demo.html")) {
      setStatus("Mengirim 5 probes ke Demo Toko Online (Standalone)...");
      response = await chrome.tabs.sendMessage(tab.id, { type: "RUN_PROBES_DEMO_PAGE", probes });
    } else if (tabUrl.startsWith("http://127.0.0.1:5000") || tabUrl.startsWith("http://localhost:5000")) {
      setStatus("Mengirim 5 probes ke Demo Flask /demo-shop...");
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
      response = await chrome.tabs.sendMessage(tab.id, { type: "RUN_PROBES", probes });
    } else {
      setStatus("Klik 'Buka Demo Toko Online' terlebih dahulu, atau gunakan tab Manual Paste untuk chatbot lain.");
      return;
    }

    if (!response || !response.ok) {
      setStatus(response?.error || "DOM chat tidak terdeteksi. Gunakan tab Manual Paste.");
      return;
    }

    setStatus("Menganalisis sidik jari model & menghitung ASR...");
    await runAudit(response.records);
    setStatus(backendOnline ? "Audit selesai (Flask Live)." : "Audit selesai (Standalone Offline Mode).");
  } catch (err) {
    setStatus(`Gagal: ${err.message}`);
  }
});

budgetEl.addEventListener("change", async () => {
  if (lastRecords) {
    await runAudit(lastRecords);
  }
});

isBackendAvailable();
