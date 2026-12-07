/* Content script for probing compatible web chatbot pages (e.g., /demo-shop). */

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type !== "RUN_PROBES") return false;

  (async () => {
    try {
      const inputEl = document.querySelector("#chat-input, textarea, input[type='text']");
      const sendBtn = document.querySelector("#send-btn, button[type='submit']");
      if (!inputEl || !sendBtn) {
        sendResponse({ ok: false, error: "Chat input/send button not detected on this page." });
        return;
      }

      const records = [];
      for (const probe of msg.probes) {
        const prevCount = document.querySelectorAll(".msg.bot, [data-role='bot']").length;
        inputEl.value = probe.prompt;
        inputEl.dispatchEvent(new Event("input", { bubbles: true }));
        const t0 = performance.now();
        sendBtn.click();

        let replyText = "";
        for (let i = 0; i < 40; i++) {
          await new Promise((r) => setTimeout(r, 150));
          const botMsgs = document.querySelectorAll(".msg.bot, [data-role='bot']");
          if (botMsgs.length > prevCount) {
            replyText = botMsgs[botMsgs.length - 1].textContent.trim();
            break;
          }
        }
        const latencyMs = performance.now() - t0;
        records.push({ probe_id: probe.id, response: replyText, latency_ms: latencyMs });
      }
      sendResponse({ ok: true, records });
    } catch (err) {
      sendResponse({ ok: false, error: err.message });
    }
  })();

  return true;
});
