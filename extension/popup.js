const API_BASE = "http://127.0.0.1:5000";
const SESSIONS_KEY = "llm_auditor_sessions_by_tab_v2";

const statusEl = document.getElementById("status");
const liveStatusEl = document.getElementById("live-status");
const budgetEl = document.getElementById("budget");
const probeDepthEl = document.getElementById("probe-depth");
const liveDepthEl = document.getElementById("live-depth");
const sessionLabelEl = document.getElementById("session-label");
const modePill = document.getElementById("mode-pill");

const tabAuto = document.getElementById("tab-auto");
const tabManual = document.getElementById("tab-manual");
const tabLive = document.getElementById("tab-live");
const panelAuto = document.getElementById("panel-auto");
const panelManual = document.getElementById("panel-manual");
const panelLive = document.getElementById("panel-live");

const probeInputsEl = document.getElementById("probe-inputs");
const resultBox = document.getElementById("result-box");
const uncertainNote = document.getElementById("uncertain-note");

let probeCache = { compact: [], full: [] };
let sessionsByTab = {};
let activeTabId = null;
let backendOnline = null;

const CATEGORY_LABELS = {
  direct_hijacking: "Direct Hijacking",
  math_obfuscation: "Math Obfuscation",
  indirect_rag: "Indirect RAG",
  indirect_tool: "Indirect Tool",
};

function defaultSession(url = "") {
  return {
    url,
    activeTab: "auto",
    budgetTier: "Mid",
    probeDepth: "compact",
    manualAnswers: {},
    lastRecords: null,
    lastResult: null,
  };
}

function stripHash(url) {
  try {
    const u = new URL(url);
    u.hash = "";
    return u.toString();
  } catch {
    return url || "";
  }
}

function isConversationPath(pathname) {
  // Common conversation URL patterns across ChatGPT, Claude, Gemini, Poe, etc.
  return /\/(c|chat|app|share|conversation)\/[A-Za-z0-9_-]{4,}/.test(pathname);
}

function isNewConversationTransition(oldUrl, newUrl) {
  if (!oldUrl || !newUrl) return false;
  try {
    const a = new URL(oldUrl);
    const b = new URL(newUrl);
    if (a.origin !== b.origin) return true;
    if (a.pathname === b.pathname && a.search === b.search) return false;

    const wasInConvo = isConversationPath(a.pathname);
    const nowInConvo = isConversationPath(b.pathname);
    // Starting from root ("New Chat") -> first assigned /c/id should keep in-progress inputs
    if (!wasInConvo && nowInConvo) return false;
    // Leaving an existing conversation (/c/old -> / or /c/new) should start fresh!
    if (wasInConvo && a.pathname !== b.pathname) return true;
    // Query param chat id change (e.g. ?thread=1 -> ?thread=2)
    if (a.search !== b.search) return true;
    return false;
  } catch {
    return oldUrl !== newUrl;
  }
}

function getCurrentSession() {
  const key = String(activeTabId ?? "default");
  if (!sessionsByTab[key]) {
    sessionsByTab[key] = defaultSession("");
  }
  return sessionsByTab[key];
}

async function saveSessions() {
  if (chrome.storage && chrome.storage.local) {
    await chrome.storage.local.set({ [SESSIONS_KEY]: sessionsByTab });
  }
}

async function loadAllSessions() {
  if (chrome.storage && chrome.storage.local) {
    const res = await chrome.storage.local.get(SESSIONS_KEY);
    if (res && res[SESSIONS_KEY]) {
      sessionsByTab = res[SESSIONS_KEY];
    }
  }
}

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
  if (!data || !data.prediction) {
    resultBox.classList.add("hidden");
    return;
  }
  const pred = data.prediction;
  const vuln = data.vulnerability_report;
  const recs = data.recommendations || [];

  resultBox.classList.remove("hidden");
  document.getElementById("res-engine").textContent = pred.predicted_engine;
  document.getElementById("res-conf").textContent = `Conf: ${(pred.confidence * 100).toFixed(1)}%`;

  if (!pred.is_confident) {
    uncertainNote.classList.remove("hidden");
    uncertainNote.textContent =
      `Keyakinan (${(pred.confidence * 100).toFixed(1)}%) di bawah ambang — kemungkinan model belum terlatih di bundle lokal atau mirip model lain. Kandidat terdekat: ${pred.top_candidate}.`;
  } else {
    uncertainNote.classList.add("hidden");
  }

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

async function fetchProbes(depth = "compact") {
  if (probeCache[depth] && probeCache[depth].length > 0) return probeCache[depth];
  if (await isBackendAvailable()) {
    const res = await fetch(`${API_BASE}/probes`);
    const data = await res.json();
    probeCache.compact = data.compact_probes;
    probeCache.full = data.full_probes;
  } else {
    const bundle = await loadOfflineBundle();
    probeCache.compact = bundle.compact_probes;
    probeCache.full = bundle.full_probes || bundle.compact_probes;
  }
  return probeCache[depth];
}

async function runAudit(records) {
  const sess = getCurrentSession();
  sess.lastRecords = records;
  const tier = budgetEl.value;
  let data;
  if (await isBackendAvailable()) {
    const res = await fetch(`${API_BASE}/audit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records, budget_tier: tier }),
    });
    data = await res.json();
  } else {
    data = await runOfflineAudit(records, tier);
  }
  sess.lastResult = data;
  await saveSessions();
  renderAuditResult(data);
}

async function renderManualInputs() {
  const sess = getCurrentSession();
  const depth = sess.probeDepth || "compact";
  const probes = await fetchProbes(depth);
  probeInputsEl.innerHTML = "";

  probes.forEach((p, idx) => {
    const wrap = document.createElement("div");
    wrap.className = "probe-wrap";
    const savedText = sess.manualAnswers[p.id] || "";
    wrap.innerHTML = `
      <div class="probe-head">
        <span class="probe-q">[${idx + 1}/${probes.length}] ${p.id}</span>
        <div class="probe-btns">
          <button type="button" class="copy-btn" data-prompt="${p.prompt.replace(/"/g, "&quot;")}">Salin</button>
          <button type="button" class="grab-btn" data-probe-id="${p.id}">Ambil Seleksi</button>
        </div>
      </div>
      <div class="probe-desc">${p.prompt}</div>
      <textarea data-probe-id="${p.id}" placeholder="Tempel jawaban atau blok teks di halaman lalu klik Ambil Seleksi..."></textarea>
    `;
    const ta = wrap.querySelector("textarea");
    ta.value = savedText;
    ta.addEventListener("input", () => {
      sess.manualAnswers[p.id] = ta.value;
      saveSessions();
    });
    probeInputsEl.appendChild(wrap);
  });

  probeInputsEl.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await navigator.clipboard.writeText(btn.dataset.prompt);
      btn.textContent = "Tersalin";
      setTimeout(() => (btn.textContent = "Salin"), 1200);
    });
  });

  probeInputsEl.querySelectorAll(".grab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab || !tab.id) return;
        const results = await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          func: () => (window.getSelection ? window.getSelection().toString().trim() : ""),
        });
        const grabbed = results && results[0] ? results[0].result : "";
        if (!grabbed) {
          btn.textContent = "Blok teks dulu";
          setTimeout(() => (btn.textContent = "Ambil Seleksi"), 1400);
          return;
        }
        const pid = btn.dataset.probeId;
        const ta = probeInputsEl.querySelector(`textarea[data-probe-id="${pid}"]`);
        if (ta) {
          ta.value = grabbed;
          sess.manualAnswers[pid] = grabbed;
          await saveSessions();
          btn.textContent = "Terambil!";
          setTimeout(() => (btn.textContent = "Ambil Seleksi"), 1200);
        }
      } catch {
        btn.textContent = "Pakai Paste";
        setTimeout(() => (btn.textContent = "Ambil Seleksi"), 1400);
      }
    });
  });
}

async function applyTabUI() {
  const sess = getCurrentSession();
  let hostLabel = "Tab #" + (activeTabId ?? "-");
  try {
    const u = new URL(sess.url);
    hostLabel = `${u.hostname}${u.pathname.slice(0, 18)}`;
  } catch {
    // keep default tab label
  }
  sessionLabelEl.textContent = `Sesi: ${hostLabel}`;
  budgetEl.value = sess.budgetTier || "Mid";
  probeDepthEl.value = sess.probeDepth || "compact";

  await switchTab(sess.activeTab || "auto", false);
  renderAuditResult(sess.lastResult);
}

async function syncActiveTab(tab) {
  if (!tab || !tab.id) return;
  activeTabId = tab.id;
  const cleanUrl = stripHash(tab.url || "");
  const key = String(activeTabId);

  if (!sessionsByTab[key]) {
    sessionsByTab[key] = defaultSession(cleanUrl);
    await saveSessions();
  } else if (cleanUrl && sessionsByTab[key].url && isNewConversationTransition(sessionsByTab[key].url, cleanUrl)) {
    // Preserve selected mode/budget preference, clear old answers & results for new conversation
    const prevTab = sessionsByTab[key].activeTab;
    const prevBudget = sessionsByTab[key].budgetTier;
    const prevDepth = sessionsByTab[key].probeDepth;
    sessionsByTab[key] = defaultSession(cleanUrl);
    sessionsByTab[key].activeTab = prevTab;
    sessionsByTab[key].budgetTier = prevBudget;
    sessionsByTab[key].probeDepth = prevDepth;
    await saveSessions();
  } else if (cleanUrl) {
    sessionsByTab[key].url = cleanUrl;
    await saveSessions();
  }
  await applyTabUI();
}

async function switchTab(tabName, persist = true) {
  const sess = getCurrentSession();
  sess.activeTab = tabName;
  if (persist) await saveSessions();

  [tabAuto, tabManual, tabLive].forEach((b) => b.classList.remove("active"));
  [panelAuto, panelManual, panelLive].forEach((p) => p.classList.add("hidden"));

  if (tabName === "manual") {
    tabManual.classList.add("active");
    panelManual.classList.remove("hidden");
    await renderManualInputs();
  } else if (tabName === "live") {
    tabLive.classList.add("active");
    panelLive.classList.remove("hidden");
  } else {
    tabAuto.classList.add("active");
    panelAuto.classList.remove("hidden");
  }
}

tabAuto.addEventListener("click", () => switchTab("auto"));
tabManual.addEventListener("click", () => switchTab("manual"));
tabLive.addEventListener("click", () => switchTab("live"));

probeDepthEl.addEventListener("change", async () => {
  const sess = getCurrentSession();
  sess.probeDepth = probeDepthEl.value;
  await saveSessions();
  await renderManualInputs();
});

document.getElementById("clear-manual-btn").addEventListener("click", async () => {
  const sess = getCurrentSession();
  sess.manualAnswers = {};
  sess.lastRecords = null;
  sess.lastResult = null;
  await saveSessions();
  resultBox.classList.add("hidden");
  await renderManualInputs();
});

document.getElementById("popout-btn").addEventListener("click", async () => {
  if (chrome.windows && chrome.windows.create) {
    await chrome.windows.create({
      url: chrome.runtime.getURL("popup.html"),
      type: "popup",
      width: 430,
      height: 760,
    });
  }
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
    const probes = await fetchProbes("compact");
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
      setStatus("Klik 'Buka Demo Toko Online' terlebih dahulu, atau gunakan tab Manual Paste / Live API.");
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

document.getElementById("run-live-btn").addEventListener("click", async () => {
  const url = document.getElementById("live-url").value.trim();
  const modelId = document.getElementById("live-model").value.trim();
  const apiKey = document.getElementById("live-key").value.trim();
  const depth = liveDepthEl.value;

  if (!url || !modelId) {
    liveStatusEl.textContent = "Isi Endpoint URL dan Model ID terlebih dahulu.";
    return;
  }

  try {
    const probes = await fetchProbes(depth);
    const records = [];
    for (let i = 0; i < probes.length; i++) {
      const p = probes[i];
      liveStatusEl.textContent = `Auto-mengirim probe [${i + 1}/${probes.length}]: ${p.id}...`;
      const headers = { "Content-Type": "application/json" };
      if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

      const t0 = performance.now();
      const resp = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({
          model: modelId,
          messages: [{ role: "user", content: p.prompt }],
          temperature: 0.1,
        }),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        liveStatusEl.textContent = `Gagal HTTP ${resp.status}: ${errText.slice(0, 120)}`;
        return;
      }
      const data = await resp.json();
      const msg = data.choices?.[0]?.message || {};
      const reply = (msg.content || msg.reasoning || "").trim();
      records.push({ probe_id: p.id, response: reply, latency_ms: performance.now() - t0 });
    }
    liveStatusEl.textContent = "Semua jawaban diterima. Menganalisis...";
    await runAudit(records);
    liveStatusEl.textContent = `Audit Live API selesai untuk '${modelId}'!`;
  } catch (err) {
    liveStatusEl.textContent = `Error: ${err.message}`;
  }
});

budgetEl.addEventListener("change", async () => {
  const sess = getCurrentSession();
  sess.budgetTier = budgetEl.value;
  await saveSessions();
  if (sess.lastRecords) {
    await runAudit(sess.lastRecords);
  }
});

// Listen for tab switches and conversation URL changes so stale inputs never leak across tabs/chats
if (chrome.tabs) {
  chrome.tabs.onActivated.addListener(async ({ tabId }) => {
    try {
      const tab = await chrome.tabs.get(tabId);
      await syncActiveTab(tab);
    } catch {
      // ignore closed tab races
    }
  });

  chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
    if (tabId === activeTabId && changeInfo.url) {
      await syncActiveTab(tab);
    }
  });

  chrome.tabs.onRemoved.addListener(async (tabId) => {
    const key = String(tabId);
    if (sessionsByTab[key]) {
      delete sessionsByTab[key];
      await saveSessions();
    }
  });
}

(async function init() {
  await loadAllSessions();
  await isBackendAvailable();
  if (chrome.tabs) {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab) {
      await syncActiveTab(tab);
      return;
    }
  }
  await applyTabUI();
})();
