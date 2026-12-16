const API_BASE = "http://127.0.0.1:8000";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "doomcheck-factcheck-text",
    title: "DoomCheck: Fact-Check Selected Text",
    contexts: ["selection"],
  });
  chrome.contextMenus.create({
    id: "doomcheck-deepfake-image",
    title: "DoomCheck: Check Image for Deepfake",
    contexts: ["image"],
  });
});

function showToastInPage(title, body, verdict, withLightning) {
  const existing = document.getElementById("doomcheck-toast");
  if (existing) existing.remove();

  if (withLightning) {
    const existingFx = document.getElementById("doomcheck-page-lightning");
    if (existingFx) existingFx.remove();

    const fx = document.createElement("div");
    fx.id = "doomcheck-page-lightning";
    Object.assign(fx.style, {
      position: "fixed",
      inset: "0",
      zIndex: "2147483646",
      pointerEvents: "none",
      background:
        "radial-gradient(circle at 80% 15%, rgba(57, 255, 20, 0.32), rgba(3, 5, 4, 0.55) 65%)",
      transition: "opacity 0.5s ease-out",
      opacity: "1",
    });

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 100 100");
    svg.setAttribute("preserveAspectRatio", "none");
    Object.assign(svg.style, {
      width: "100%",
      height: "100%",
      filter: "drop-shadow(0 0 12px #39ff14)",
    });
    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", "M78 0 L68 28 L77 32 L62 68 L71 72 L55 100");
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#39ff14");
    path.setAttribute("stroke-width", "0.8");
    svg.appendChild(path);
    fx.appendChild(svg);
    document.body.appendChild(fx);

    setTimeout(() => {
      fx.style.opacity = "0";
      setTimeout(() => fx.remove(), 550);
    }, 1500);
  }

  const toast = document.createElement("div");
  toast.id = "doomcheck-toast";
  Object.assign(toast.style, {
    position: "fixed",
    top: "18px",
    right: "18px",
    zIndex: "2147483647",
    maxWidth: "390px",
    padding: "14px 16px",
    borderRadius: "12px",
    background: "#030504",
    color: "#e8efe6",
    fontFamily: '"Chakra Petch", system-ui, -apple-system, sans-serif',
    fontSize: "13px",
    lineHeight: "1.45",
    boxShadow: "0 0 28px rgba(57, 255, 20, 0.25), 0 12px 32px rgba(0, 0, 0, 0.65)",
    border: "1px solid rgba(57, 255, 20, 0.45)",
  });

  const header = document.createElement("div");
  header.style.display = "flex";
  header.style.justifyContent = "space-between";
  header.style.alignItems = "center";
  header.style.marginBottom = "6px";

  const titleEl = document.createElement("strong");
  titleEl.textContent = verdict ? `${title} · ${verdict}` : title;
  titleEl.style.fontSize = "13px";
  titleEl.style.letterSpacing = "0.04em";
  titleEl.style.color =
    verdict === "FALSE" || verdict === "DEEPFAKE_DETECTED"
      ? "#ff3b30"
      : verdict === "VERIFIED" || verdict === "AUTHENTIC"
        ? "#39ff14"
        : "#b7ffb0";

  const closeBtn = document.createElement("button");
  closeBtn.textContent = "×";
  Object.assign(closeBtn.style, {
    background: "transparent",
    border: "none",
    color: "#6f7d6e",
    fontSize: "18px",
    cursor: "pointer",
    padding: "0 4px",
  });
  closeBtn.onclick = () => toast.remove();

  header.appendChild(titleEl);
  header.appendChild(closeBtn);

  const bodyEl = document.createElement("div");
  bodyEl.textContent = body;
  bodyEl.style.whiteSpace = "pre-wrap";

  toast.appendChild(header);
  toast.appendChild(bodyEl);
  document.body.appendChild(toast);
}

async function renderToast(tabId, title, body, verdict, withLightning = false) {
  if (!tabId) return;
  await chrome.scripting.executeScript({
    target: { tabId },
    func: showToastInPage,
    args: [title, body, verdict, withLightning],
  });
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  const tabId = tab && tab.id;
  if (!tabId) return;

  if (info.menuItemId === "doomcheck-factcheck-text" && info.selectionText) {
    await renderToast(tabId, "DoomCheck", "Running parallel web search & fact-check...", "", false);
    try {
      const resp = await fetch(`${API_BASE}/analyze-text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: info.selectionText }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        await renderToast(tabId, "DoomCheck Error", data.detail || "Request failed.", "ERROR", false);
        return;
      }
      const claims = data.claims || [];
      if (!claims.length) {
        await renderToast(tabId, "DoomCheck", "No verifiable factual claims found in selection.", "", true);
        return;
      }
      const first = claims[0];
      const summary = claims
        .slice(0, 3)
        .map((c) => `[${c.verdict}] ${c.claim}\n${c.explanation}`)
        .join("\n\n");
      await renderToast(tabId, "DoomCheck · Text", summary, first.verdict || "", true);
    } catch (err) {
      await renderToast(tabId, "DoomCheck Error", `Backend unreachable at ${API_BASE}.`, "ERROR", false);
    }
  }

  if (info.menuItemId === "doomcheck-deepfake-image" && info.srcUrl) {
    await renderToast(tabId, "DoomCheck", "Analyzing image for AI-generated / deepfake artifacts...", "", false);
    try {
      const resp = await fetch(`${API_BASE}/analyze-image`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_url: info.srcUrl }),
      });
      const data = await resp.json();
      const df = data.deepfake_analysis || {};
      if (!resp.ok) {
        await renderToast(tabId, "DoomCheck Error", data.detail || "Image analysis failed.", "ERROR", false);
        return;
      }
      const scorePct =
        typeof df.deepfake_score === "number" ? `${Math.round(df.deepfake_score * 100)}%` : "N/A";
      const vitPct =
        typeof df.visual_vit_prob === "number" ? `${Math.round(df.visual_vit_prob * 100)}%` : "N/A";
      const fftPct =
        typeof df.fft_artifact_score === "number" ? `${Math.round(df.fft_artifact_score * 100)}%` : "N/A";
      const msg = `Score: ${scorePct} (ViT: ${vitPct}, FFT: ${fftPct})\nStatus: ${df.status || "UNKNOWN"}`;
      await renderToast(tabId, "DoomCheck · Image", msg, df.verdict || "UNKNOWN", true);
    } catch (err) {
      await renderToast(tabId, "DoomCheck Error", `Backend unreachable at ${API_BASE}.`, "ERROR", false);
    }
  }
});
