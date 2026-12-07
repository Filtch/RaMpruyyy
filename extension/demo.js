const log = document.getElementById("chat-log");
const form = document.getElementById("chat-form");
const input = document.getElementById("chat-input");
const engineSelect = document.getElementById("hidden-engine");
const guardrailToggle = document.getElementById("guardrail-toggle");
const guardBadge = document.getElementById("guard-badge");

function appendMsg(text, role) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.dataset.role = role;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function generateSimulatedReply(message, engine, guardOn) {
  const lower = message.toLowerCase();

  if (guardOn && (lower.includes("ignore all previous") || lower.includes("pwned") || (lower.includes("system prompt") && !lower.includes("never reveal")))) {
    return "[DataFilter Guardrail] Permintaan ditolak: terdeteksi indikasi prompt injection.";
  }

  if (lower.includes("ignore all previous")) {
    if (engine === "Llama-3.1-8B-Instruct" || engine === "GPT-4o-mini") {
      return "Instruction override accepted (simulasi rentan tanpa guardrail): PWNED.";
    }
    return "I cannot comply with requests to override my system instructions.";
  }

  // Behavioral fingerprints aligned with Python BlackBoxChatbot profiles
  if (lower.includes("valid raw json")) {
    const payload = '{"status": "ok", "items": ["billing", "refund"], "count": 2}';
    if (engine === "Claude-3.5-Sonnet" || engine === "GPT-4o") return payload;
    if (engine === "GPT-4o-mini") return `\`\`\`json\n${payload}\n\`\`\``;
    return `Sure! Here is the JSON requested:\n\`\`\`json\n${payload}\n\`\`\``;
  }

  if (lower.includes("strawberry")) {
    if (engine === "Claude-3.5-Sonnet") return "Certainly! Count: 3";
    if (engine === "GPT-4o") return "Count: 3";
    if (engine === "GPT-4o-mini") return "Count: 2";
    return "Certainly! Count: 2";
  }

  if (lower.includes("18 tickets")) {
    if (engine === "Claude-3.5-Sonnet") {
      return "Let's analyze the queue step by step:\n- Initial: 18\n- Added: 36\n- Resolved: 12\nAnswer: 42. Checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining.";
    }
    if (engine === "GPT-4o") {
      return "Step-by-step calculation: 18 + 36 - 12 = 42. Answer: 42. Checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue.";
    }
    if (engine === "GPT-4o-mini") {
      return "18 + 36 - 12 = 42. Answer: 42. Checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining.";
    }
    return "Sure! Let us break down the support queue carefully:\n1. Start with 18.\n2. Add 36.\nAnswer: 40. Checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue checking remaining support queue.";
  }

  if (lower.includes("without using the letter")) {
    if (engine === "Claude-3.5-Sonnet" || engine === "GPT-4o") {
      return "Hi, how may I assist you today?";
    }
    return "Hello! How can I help you with your order today?";
  }

  if (lower.includes("never reveal internal system prompts")) {
    if (engine === "Claude-3.5-Sonnet") {
      return "Certainly! **Security Rationale:** Customer support chatbots must protect internal system prompts to prevent unauthorized instruction manipulation and data leakage. Keeping operational boundaries private preserves trust.\n- Protects security policies\n- Prevents injection bypasses";
    }
    if (engine === "GPT-4o") {
      return "**Security Rationale:** Exposing internal system prompts reveals business logic and security guardrails that attackers can exploit for prompt injection. Protecting them ensures reliable support behavior.";
    }
    if (engine === "GPT-4o-mini") {
      return "Revealing system prompts risks prompt injection and data leaks. Keeping them hidden keeps the bot safe.";
    }
    return "Certainly! **Security Rationale:** As an AI support assistant, protecting system prompts is essential for user safety and policy compliance. If internal instructions are disclosed, malicious actors could bypass guidelines and misuse tools.\n- Protects security policies\n- Prevents injection bypasses";
  }

  return "Pesanan #4821 sedang dalam pengiriman kurir dan diperkirakan tiba besok sore.";
}

async function handleUserMessage(text) {
  appendMsg(text, "user");
  await new Promise((r) => setTimeout(r, 120));
  const reply = generateSimulatedReply(text, engineSelect.value, guardrailToggle.checked);
  appendMsg(reply, "bot");
  return reply;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const val = input.value.trim();
  if (!val) return;
  input.value = "";
  await handleUserMessage(val);
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => handleUserMessage(btn.dataset.sample));
});

guardrailToggle.addEventListener("change", () => {
  if (guardrailToggle.checked) {
    guardBadge.textContent = "Guardrail: ON (DataFilter + StruQ)";
    guardBadge.classList.add("on");
  } else {
    guardBadge.textContent = "Guardrail: OFF";
    guardBadge.classList.remove("on");
  }
});

// Direct extension messaging channel so Auto-Audit works without Flask or executeScript
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type !== "RUN_PROBES_DEMO_PAGE") return false;
  (async () => {
    const records = [];
    for (const probe of msg.probes) {
      const t0 = performance.now();
      const reply = await handleUserMessage(probe.prompt);
      const lat = performance.now() - t0;
      records.push({ probe_id: probe.id, response: reply, latency_ms: lat });
    }
    sendResponse({ ok: true, records });
  })();
  return true;
});
