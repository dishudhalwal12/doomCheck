/* DoomFilter popup controller (Manifest V3, Chrome + Firefox). */
(function () {
  "use strict";

  var ext = globalThis.browser || globalThis.chrome;

  var BACKEND_URL = "http://127.0.0.1:8000";
  var ANALYZE_TIMEOUT_MS = 15 * 60 * 1000;
  var YOUTUBE_ID_RE = /^[A-Za-z0-9_-]{11}$/;

  var els = {};
  var state = {
    activeTab: null,
    tabInfo: inspectTabUrl(""),
    busy: false,
    activeAction: null,
    actionSeq: 0,
    abortController: null,
    statusTimers: [],
    elapsedTimer: 0,
    scanPhaseTimer: 0,
    scanStartedAt: 0,
    scanLaunchInFlight: false,
    scanPollTimer: 0,
    streamStatusText: "",
    lastTimeline: null,
    lastDeepfakeAnalysis: null,
    resultIsDeepfake: null,
    resultUpdatedAt: 0,
    lightningFiredForScan: false,
    apiKeyValue: "",
    initialized: false
  };

  function RequestError(message, code) {
    this.name = "RequestError";
    this.message = message || "Request failed.";
    this.code = code || "request";
    if (Error.captureStackTrace) {
      Error.captureStackTrace(this, RequestError);
    }
  }
  RequestError.prototype = Object.create(Error.prototype);
  RequestError.prototype.constructor = RequestError;

  // -------------------------------------------------------------------------
  // URL / platform detection
  // -------------------------------------------------------------------------

  function extractYouTubeId(url) {
    var host = url.hostname.toLowerCase();
    if (host === "youtu.be" || host === "www.youtu.be" || host === "m.youtu.be") {
      var part = url.pathname.split("/").filter(Boolean)[0] || "";
      return YOUTUBE_ID_RE.test(part) ? part : null;
    }
    if (
      host === "youtube.com" ||
      host.endsWith(".youtube.com") ||
      host === "youtube-nocookie.com" ||
      host.endsWith(".youtube-nocookie.com")
    ) {
      if (url.pathname === "/watch" || url.pathname.indexOf("/watch/") === 0) {
        var v = url.searchParams.get("v") || "";
        return YOUTUBE_ID_RE.test(v) ? v : null;
      }
      var match = url.pathname.match(/^\/(shorts|live|embed|v)\/([^/]+)/);
      if (match && YOUTUBE_ID_RE.test(match[2])) {
        return match[2];
      }
    }
    return null;
  }

  function inspectTabUrl(rawUrl) {
    var fallback = {
      platform: "other",
      platformLabel: "NO TAB",
      scanSupported: false,
      deepfakeSupported: false,
      detail: "Open a YouTube, X, or Instagram video to analyze."
    };

    if (typeof rawUrl !== "string" || !rawUrl) {
      return fallback;
    }

    var url;
    try {
      url = new URL(rawUrl);
    } catch (error) {
      return fallback;
    }

    if (url.protocol !== "http:" && url.protocol !== "https:") {
      return {
        platform: "other",
        platformLabel: "BROWSER PAGE",
        scanSupported: false,
        deepfakeSupported: false,
        detail: "Browser pages can't be scanned or scripted. Open a YouTube, X, or Instagram video."
      };
    }

    var host = url.hostname.toLowerCase();

    if (
      host === "youtube.com" ||
      host.endsWith(".youtube.com") ||
      host === "youtu.be" ||
      host.endsWith(".youtu.be") ||
      host === "youtube-nocookie.com" ||
      host.endsWith(".youtube-nocookie.com")
    ) {
      var videoId = extractYouTubeId(url);
      return {
        platform: "youtube",
        platformLabel: videoId ? "YOUTUBE" : "YOUTUBE · NO VIDEO",
        scanSupported: Boolean(videoId),
        deepfakeSupported: Boolean(videoId),
        detail: videoId
          ? "Ready to fact-check or detect deepfakes in this YouTube video."
          : "Open an individual video or Short to enable scanning and deepfake detection."
      };
    }

    if (host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com")) {
      var isPost = /\/status(?:es)?\/[^/]+/.test(url.pathname);
      return {
        platform: "x",
        platformLabel: isPost ? "X / TWITTER" : "X / TWITTER · NO POST",
        scanSupported: isPost,
        deepfakeSupported: isPost,
        detail: isPost
          ? "Ready to fact-check or detect deepfakes in this X video post."
          : "Open an individual post with a video to enable scanning and deepfake detection."
      };
    }

    if (
      host === "instagram.com" ||
      host.endsWith(".instagram.com") ||
      host === "instagr.am" ||
      host.endsWith(".instagr.am")
    ) {
      var isInstagramVideo = /^\/(?:reel|p|tv)\/[^/]+/.test(url.pathname) || /^\/reels\/(?!audio(?:\/|$))[^/]+/.test(url.pathname);
      return {
        platform: "instagram",
        platformLabel: isInstagramVideo ? "INSTAGRAM" : "INSTAGRAM · NO VIDEO",
        scanSupported: isInstagramVideo,
        deepfakeSupported: isInstagramVideo,
        detail: isInstagramVideo
          ? "Ready to fact-check or detect deepfakes in this Instagram reel or video post."
          : "Open an individual reel or video post to enable scanning and deepfake detection."
      };
    }

    return {
      platform: "other",
      platformLabel: "OTHER PAGE",
      scanSupported: false,
      deepfakeSupported: false,
      detail: "Open a YouTube, X/Twitter, or Instagram video to fact-check or detect deepfakes."
    };
  }

  // Mirror of the backend cache-key canonicalization so a scan always sends
  // the same URL string for the same video (watch?v= / x.com / instagram reel).
  function canonicalizeScanUrl(rawUrl) {
    try {
      var url = new URL(rawUrl);
      var host = url.hostname.toLowerCase();
      var videoId = extractYouTubeId(url);
      if (videoId) {
        return "https://www.youtube.com/watch?v=" + videoId;
      }
      if (host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com")) {
        url.protocol = "https:";
        url.host = "x.com";
        url.search = "";
        url.hash = "";
        url.pathname = url.pathname.replace(/\/+$/, "") || "/";
        return url.href;
      }
      if (
        host === "instagram.com" || host.endsWith(".instagram.com") ||
        host === "instagr.am" || host.endsWith(".instagr.am")
      ) {
        var path = url.pathname.replace(/\/+$/, "");
        path = path.replace(/^\/reels\//, "/reel/");
        if (/^\/(?:reel|p|tv)\/[^/]+$/.test(path)) {
          return "https://www.instagram.com" + path;
        }
      }
    } catch (error) {
      /* Fall through to the raw URL. */
    }
    return rawUrl;
  }

  function formatTime(seconds) {
    var total = Math.max(0, Math.floor(Number(seconds) || 0));
    var hours = Math.floor(total / 3600);
    var minutes = Math.floor((total % 3600) / 60);
    var secs = total % 60;
    if (hours > 0) {
      return hours + ":" + String(minutes).padStart(2, "0") + ":" + String(secs).padStart(2, "0");
    }
    return minutes + ":" + String(secs).padStart(2, "0");
  }

  function firstTriggerSec(timeline) {
    if (!timeline || !Array.isArray(timeline.triggers) || !timeline.triggers.length) {
      return null;
    }
    var min = Infinity;
    timeline.triggers.forEach(function (trigger) {
      var value = Number(trigger && trigger.trigger_sec);
      if (Number.isFinite(value) && value >= 0 && value < min) {
        min = value;
      }
    });
    return Number.isFinite(min) ? min : null;
  }

  // -------------------------------------------------------------------------
  // UI state helpers
  // -------------------------------------------------------------------------

  function cacheElements() {
    els.tabUrl = document.getElementById("tabUrl");
    els.platformPill = document.getElementById("platformPill");
    els.scanBtn = document.getElementById("scanBtn");
    els.deepfakeBtn = document.getElementById("deepfakeBtn");
    els.scanBtnLabel = els.scanBtn.querySelector(".btn-label");
    els.deepfakeBtnLabel = els.deepfakeBtn.querySelector(".btn-label");
    els.pipelineFeed = document.getElementById("pipelineFeed");
    els.pipelineLog = document.getElementById("pipelineLog");
    els.apiKeyInput = document.getElementById("apiKeyInput");
    els.healthPill = document.getElementById("healthPill");
    els.healthLabel = document.getElementById("healthLabel");
    els.scanProgress = document.getElementById("scanProgress");
    els.deepfakeProgress = document.getElementById("deepfakeProgress");
    els.advancedToggle = document.getElementById("advancedToggle");
    els.advancedPanel = document.getElementById("advancedPanel");
    els.faceDot = document.getElementById("faceDot");
    els.lipDot = document.getElementById("lipDot");
    els.autoPauseToggle = document.getElementById("autoPauseToggle");
    els.toggleState = document.getElementById("toggleState");
    els.toggleRow = document.getElementById("toggleRow");
    els.statusPanel = document.getElementById("statusPanel");
    els.statusTitle = document.getElementById("statusTitle");
    els.statusDetail = document.getElementById("statusDetail");
    els.forensicsPanel = document.getElementById("forensicsPanel");
    els.forensicsState = document.getElementById("forensicsState");
    els.faceIntegrityValue = document.getElementById("faceIntegrityValue");
    els.lipSyncValue = document.getElementById("lipSyncValue");
    els.forensicTags = document.getElementById("forensicTags");
    els.forensicPlain = document.getElementById("forensicPlain");
    els.modelBreakdown = document.getElementById("modelBreakdown");
    els.forensicSemantic = document.getElementById("forensicSemantic");
    els.verdictReportPanel = document.getElementById("verdictReportPanel");
    els.verdictSummaryPill = document.getElementById("verdictSummaryPill");
    els.heroCard = document.getElementById("heroCard");
    els.heroVerdictTitle = document.getElementById("heroVerdictTitle");
    els.heroVerdictSummary = document.getElementById("heroVerdictSummary");
    els.haloImg = document.getElementById("haloImg");
    els.scanSlot = document.getElementById("scanSlot");
    els.deepfakeSlot = document.getElementById("deepfakeSlot");
    els.scanCancelSlot = document.getElementById("scanCancelSlot");
    els.resultActionSlot = document.getElementById("resultActionSlot");
    els.resultSecondarySlot = document.getElementById("resultSecondarySlot");
    els.scanErrorBanner = document.getElementById("scanErrorBanner");
    els.scanElapsed = document.getElementById("scanElapsed");
    els.videoPreviewImg = document.getElementById("videoPreviewImg");
    els.previewFallback = document.getElementById("previewFallback");
    els.previewFallbackLabel = document.getElementById("previewFallbackLabel");
    els.badgeCheckIcon = document.getElementById("badgeCheckIcon");
    els.badgeAlertIcon = document.getElementById("badgeAlertIcon");
    els.resultStatusCheck = document.getElementById("resultStatusCheck");
    els.resultStatusAlert = document.getElementById("resultStatusAlert");
    els.resultSummaryText = document.getElementById("resultSummaryText");
    els.resultFooterTitle = document.getElementById("resultFooterTitle");
    els.resultChips = document.getElementById("resultChips");
    els.verdictReportList = document.getElementById("verdictReportList");
    els.floatBtn = document.getElementById("floatBtn");
    els.audioFileInput = document.getElementById("audioFileInput");
    els.audioCheckResult = document.getElementById("audioCheckResult");
  }

  function safeHttpUrl(value) {
    if (typeof value !== "string") return null;
    var raw = value.trim();
    if (!raw) return null;
    try {
      var parsed = new URL(raw);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
      return parsed.href;
    } catch (error) {
      return null;
    }
  }

  function clearStatusTimers() {
    state.statusTimers.forEach(function (timer) {
      clearTimeout(timer);
    });
    state.statusTimers = [];
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = 0;
    }
    if (state.scanPhaseTimer) {
      clearInterval(state.scanPhaseTimer);
      state.scanPhaseTimer = 0;
    }
    state.scanStartedAt = 0;
    if (state.scanPollTimer) {
      clearInterval(state.scanPollTimer);
      state.scanPollTimer = 0;
    }
    state.streamStatusText = "";
  }

  function stopScanPoll() {
    if (state.scanPollTimer) {
      clearInterval(state.scanPollTimer);
      state.scanPollTimer = 0;
    }
  }

  // Honest backend/forensics status in the header pill (never hardcoded).
  function setHealthPill(stateName, label, title) {
    if (els.healthPill) {
      els.healthPill.dataset.state = stateName;
      if (title) els.healthPill.title = title;
    }
    if (els.healthLabel) {
      els.healthLabel.textContent = label;
    }
  }

  async function refreshHealthStatus() {
    if (!els.healthPill || !els.healthLabel) {
      return;
    }
    var controller = new AbortController();
    var timer = setTimeout(function () {
      try {
        controller.abort();
      } catch (error) {
        /* ignore */
      }
    }, 3000);
    try {
      var response = await fetch(BACKEND_URL + "/health", {
        signal: controller.signal,
        cache: "no-store"
      });
      if (!response.ok) {
        throw new Error("health HTTP " + response.status);
      }
      var data = await response.json();
      var status = String((data && data.deepfake_status) || "").toUpperCase();
      var llmConfigured = Boolean(data && data.llm_configured);
      if (!llmConfigured) {
        setHealthPill("warn", "NO LLM KEY", "Deepfake detection works locally, but fact-check needs an LLM API key configured on the backend.");
      } else if (status === "DISABLED") {
        setHealthPill("factcheck", "FACT-CHECK", "Fact-check is available; local deepfake forensics are disabled on the backend.");
      } else if (status === "ACTIVE_LOCAL") {
        setHealthPill("local", "LOCAL", "Local deepfake forensics and fact-check are available.");
      } else if (status === "ACTIVE_HF_API") {
        setHealthPill("hf", "HF API", "Deepfake forensics via the Hugging Face Inference API; fact-check is available.");
      } else if (status === "DEGRADED_MISSING_DEPS") {
        setHealthPill("degraded", "DEGRADED", "Backend reachable but some deepfake dependencies are missing.");
      } else if (status) {
        setHealthPill("degraded", "DEGRADED", "Backend reachable with an unexpected forensics status: " + status);
      } else {
        setHealthPill("offline", "OFFLINE", "Backend health response did not include a forensics status.");
      }
    } catch (error) {
      setHealthPill("offline", "OFFLINE", "Backend unreachable at " + BACKEND_URL + ".");
    } finally {
      clearTimeout(timer);
    }
  }

  function setStatus(kind, title, detail) {
    els.statusPanel.dataset.state = kind;
    els.statusTitle.textContent = title;
    els.statusDetail.textContent = detail || "";
    els.statusPanel.setAttribute("aria-busy", kind === "loading" ? "true" : "false");
  }

  function setDefaultStatus() {
    clearStatusTimers();
    var info = state.tabInfo;
    if (!state.activeTab) {
      setStatus("error", "No active tab", "Open a YouTube, X, or Instagram video and try again.");
      return;
    }
    if (info.scanSupported) {
      setStatus("idle", "Ready.", "Scan this video for false claims, or run Detect Deepfake for face and lip-sync forensics.");
    } else {
      setStatus("idle", "Analysis unavailable.", info.detail);
    }
  }

  function setForensicsPanel(stateText, faceText, faceKind, lipText, lipKind, risk) {
    if (!els.forensicsPanel) {
      return;
    }
    els.forensicsPanel.dataset.risk = risk ? "true" : "false";
    els.forensicsState.textContent = stateText;
    els.faceIntegrityValue.textContent = faceText;
    els.faceIntegrityValue.dataset.kind = faceKind;
    els.lipSyncValue.textContent = lipText;
    els.lipSyncValue.dataset.kind = lipKind;
    if (els.faceDot) {
      els.faceDot.dataset.kind = faceKind;
    }
    if (els.lipDot) {
      els.lipDot.dataset.kind = lipKind;
    }
  }

  function currentResultIsDeepfake() {
    if (typeof state.resultIsDeepfake === "boolean") {
      return state.resultIsDeepfake;
    }
    var timeline = state.lastTimeline || {};
    var analysis = state.lastDeepfakeAnalysis || timeline.deepfake_analysis || {};
    var status = String(analysis.status || "").toUpperCase();
    var verdict = String(analysis.verdict || "").toUpperCase();
    var triggers = Array.isArray(timeline.triggers) ? timeline.triggers : [];
    var hasDeepfakeTrigger = triggers.some(function (t) {
      return t && t.kind === "deepfake" &&
        (t.verdict === "FALSE" || t.verdict === "MISLEADING" || t.verdict === "OUT_OF_CONTEXT");
    });
    if (hasDeepfakeTrigger) {
      return true;
    }
    if (timeline.pipeline === "deepfake") {
      return true;
    }
    return status !== "SKIPPED" &&
      verdict !== "DISABLED_FOR_FACTCHECK_MODE" &&
      (verdict === "DEEPFAKE_DETECTED" || verdict === "SUSPICIOUS_MANIPULATION" ||
        verdict === "AUTHENTIC" || verdict === "NO_FACE_DETECTED");
  }

  function appendButtonToSlot(button, slot) {
    if (button && slot && button.parentNode !== slot) {
      slot.appendChild(button);
    }
  }

  // The 4 static buttons are reparented (listeners/IDs preserved) into the
  // idle stack, the scanning Cancel slot, or the result status-bar slot.
  function placeActionButtons(phase) {
    if (!els.scanBtn || !els.deepfakeBtn) {
      return;
    }
    if (phase === "scanning") {
      appendButtonToSlot(els.scanBtn, els.scanCancelSlot);
    } else if (phase === "result") {
      // Primary = redo of the completed mode; secondary = the other mode,
      // so neither scan type is ever unreachable from a result screen.
      if (currentResultIsDeepfake()) {
        appendButtonToSlot(els.deepfakeBtn, els.resultActionSlot);
        appendButtonToSlot(els.scanBtn, els.resultSecondarySlot);
      } else {
        appendButtonToSlot(els.scanBtn, els.resultActionSlot);
        appendButtonToSlot(els.deepfakeBtn, els.resultSecondarySlot);
      }
    } else {
      appendButtonToSlot(els.scanBtn, els.scanSlot);
      appendButtonToSlot(els.deepfakeBtn, els.deepfakeSlot);
    }
  }

  function setForensicsVisible(visible) {
    if (els.forensicsPanel) {
      els.forensicsPanel.hidden = !visible;
    }
  }

  function setPopupPhase(phase) {
    var app = document.getElementById("app");
    if (app) {
      app.dataset.phase = phase;
    }
    if (phase === "idle" || phase === "scanning") {
      setHeroTone("safe");
    }
    placeActionButtons(phase);
    if (phase === "scanning") {
      if (!state.scanPhaseTimer) {
        if (!state.scanStartedAt || state.scanStartedAt > Date.now()) {
          state.scanStartedAt = Date.now();
        }
        if (els.scanElapsed) {
          els.scanElapsed.textContent = "0:00";
        }
        state.scanPhaseTimer = setInterval(function () {
          if (els.scanElapsed && state.scanStartedAt) {
            els.scanElapsed.textContent = formatTime(Math.floor((Date.now() - state.scanStartedAt) / 1000));
          }
        }, 250);
      }
    } else if (state.scanPhaseTimer) {
      clearInterval(state.scanPhaseTimer);
      state.scanPhaseTimer = 0;
      state.scanStartedAt = 0;
    }
  }

  function setHeroTone(theme) {
    var danger = theme === "danger";
    if (els.heroCard) {
      els.heroCard.dataset.tone = danger ? "crimson" : "emerald";
    }
    // SVG elements: the hidden IDL property does not reflect to the
    // attribute in every engine, so toggle the attribute explicitly
    // (and the property too, for DOM stubs without removeAttribute).
    function setSvgHidden(el, hide) {
      if (!el) return;
      if (hide) {
        if (typeof el.setAttribute === "function") el.setAttribute("hidden", "");
      } else if (typeof el.removeAttribute === "function") {
        el.removeAttribute("hidden");
      }
      el.hidden = hide;
    }
    setSvgHidden(els.badgeCheckIcon, danger);
    setSvgHidden(els.badgeAlertIcon, !danger);
    setSvgHidden(els.resultStatusCheck, danger);
    setSvgHidden(els.resultStatusAlert, !danger);
  }

  function renderResultChips() {
    if (!els.resultChips) {
      return;
    }
    els.resultChips.textContent = "";
    var container = els.resultChips;
    var seen = {};
    var chips = [];
    function addChip(label, kind) {
      var text = String(label || "").trim();
      if (!text || seen[text]) return;
      seen[text] = true;
      chips.push({ text: text, kind: kind || "neutral" });
    }
    var timeline = state.lastTimeline || {};
    var triggers = Array.isArray(timeline.triggers) ? timeline.triggers : [];
    triggers.forEach(function (trigger) {
      if (trigger && trigger.badge_tag) {
        addChip(String(trigger.badge_tag), trigger.verdict === "VERIFIED" ? "safe" : "risk");
      }
    });
    var analysis = state.lastDeepfakeAnalysis || timeline.deepfake_analysis || {};
    var tags = Array.isArray(analysis.forensic_tags) ? analysis.forensic_tags : [];
    tags.forEach(function (tag) {
      addChip(String(tag), FORENSIC_RISK_TAGS[String(tag)] ? "risk" : "safe");
    });
    var trace = Array.isArray(analysis.model_trace) ? analysis.model_trace : [];
    trace.forEach(function (entry) {
      if (entry && entry.status === "ran" && typeof entry.score === "number") {
        var shortName = String(entry.model || "").replace(/\s*\(.*$/, "");
        addChip(shortName + " " + Math.round(Math.max(0, Math.min(1, entry.score)) * 100) + "%", entry.score >= 0.78 ? "risk" : entry.score >= 0.5 ? "neutral" : "safe");
      }
    });
    if (analysis.provenance && !analysis.provenance.generative_found) {
      addChip("C2PA CLEAN", "safe");
    }
    if (analysis.semantic_check && analysis.semantic_check.verdict) {
      var sem = String(analysis.semantic_check.verdict);
      addChip(
        sem === "VERIFIED_REAL_EVENT" ? "VERIFIED NEWS" : sem.replace(/_/g, " "),
        sem === "VERIFIED_REAL_EVENT" ? "safe" : "risk"
      );
    }
    chips.slice(0, 8).forEach(function (chip, index) {
      var el = document.createElement("div");
      el.className = "df-chip is-" + chip.kind;
      el.style.animationDelay = String(index * 55) + "ms";
      el.appendChild(document.createTextNode(chip.text));
      var icon = document.createElement("span");
      icon.className = "df-chip-icon";
      icon.setAttribute("aria-hidden", "true");
      icon.textContent = chip.kind === "risk" ? "!" : chip.kind === "safe" ? "\u2713" : "\u2022";
      el.appendChild(icon);
      container.appendChild(el);
    });
  }

  function resetForensics() {
    setForensicsVisible(false);
    if (els.forensicsPanel) {
      els.forensicsPanel.dataset.state = "idle";
    }
    setForensicsPanel("NOT RUN", "—", "unknown", "—", "unknown", false);
    if (els.forensicTags) {
      els.forensicTags.textContent = "";
    }
    if (els.forensicPlain) {
      els.forensicPlain.textContent = "";
      els.forensicPlain.hidden = true;
    }
    if (els.modelBreakdown) {
      els.modelBreakdown.textContent = "";
    }
    if (els.forensicSemantic) {
      els.forensicSemantic.textContent = "";
    }
    if (els.resultChips) {
      els.resultChips.textContent = "";
    }
  }

  var FORENSIC_RISK_TAGS = {
    "FACE SWAP": true,
    "AI GENERATED": true,
    "VOICE CLONE": true,
    "LIP-SYNC MISMATCH": true,
    "SYNTHETIC ARTIFACTS": true,
    "AI METADATA / C2PA": true,
    "PLATFORM AI LABEL": true,
    "MODEL DISAGREEMENT": true,
    "SINGLE MODEL SIGNAL": true
  };

  function renderModelBreakdown(analysis) {
    if (!els.modelBreakdown) {
      return;
    }
    els.modelBreakdown.textContent = "";
    var trace = analysis && Array.isArray(analysis.model_trace) ? analysis.model_trace : [];
    trace.forEach(function (entry) {
      var line = document.createElement("div");
      line.className = "model-breakdown-line is-" + String((entry && entry.status) || "unknown");
      var scoreText = entry && typeof entry.score === "number"
        ? Math.round(Math.max(0, Math.min(1, entry.score)) * 100) + "% "
        : "";
      var msText = entry && typeof entry.latency_ms === "number" && entry.latency_ms > 0
        ? " (" + entry.latency_ms + "ms)"
        : "";
      line.textContent =
        String((entry && entry.model) || "Model") + ": " + scoreText +
        String((entry && entry.status) || "") +
        (entry && entry.detail ? " \u2014 " + String(entry.detail) : "") + msText;
      els.modelBreakdown.appendChild(line);
    });
  }

  function renderForensicTags(analysis) {
    if (els.forensicTags) {
      els.forensicTags.textContent = "";
      var tags = analysis && Array.isArray(analysis.forensic_tags) ? analysis.forensic_tags : [];
      tags.forEach(function (tag) {
        var pill = document.createElement("span");
        pill.className = "forensic-tag" + (FORENSIC_RISK_TAGS[String(tag)] ? " is-risk" : " is-context");
        pill.textContent = String(tag);
        els.forensicTags.appendChild(pill);
      });
    }
    if (els.forensicPlain) {
      var plain = analysis && analysis.plain_verdict ? String(analysis.plain_verdict) : "";
      var reason = analysis && analysis.plain_reason ? String(analysis.plain_reason) : "";
      els.forensicPlain.textContent = plain ? plain + (reason ? " \u2014 " + reason : "") : "";
      els.forensicPlain.hidden = !plain;
    }
    renderModelBreakdown(analysis);
    renderSemanticCheck(analysis);
  }

  function renderSemanticCheck(analysis) {
    if (!els.forensicSemantic) {
      return;
    }
    els.forensicSemantic.textContent = "";
    var semantic = analysis && analysis.semantic_check;
    if (!semantic || typeof semantic !== "object") {
      return;
    }
    if (semantic.summary) {
      var label = document.createElement("div");
      label.className = "forensic-semantic-label";
      label.textContent = "FACT-CHECK CONTEXT";
      els.forensicSemantic.appendChild(label);
      var summary = document.createElement("p");
      summary.className = "forensic-semantic-summary";
      summary.textContent = String(semantic.summary);
      els.forensicSemantic.appendChild(summary);
    }
    (Array.isArray(semantic.sources) ? semantic.sources : []).slice(0, 2).forEach(function (src) {
      var safeSrc = safeHttpUrl(src && src.url);
      if (!safeSrc) {
        return;
      }
      var link = document.createElement("a");
      link.href = safeSrc;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "forensic-semantic-link";
      link.textContent = String((src && src.title) || safeSrc).slice(0, 90);
      els.forensicSemantic.appendChild(link);
    });
  }

  function setForensicsAnalyzing() {
    setForensicsVisible(true);
    if (els.forensicsPanel) {
      els.forensicsPanel.dataset.state = "loading";
    }
    setForensicsPanel("ANALYZING…", "—", "unknown", "—", "unknown", false);
  }

  function formatForensicsPercent(score) {
    var value = Number(score);
    if (!Number.isFinite(value)) {
      return "";
    }
    var clamped = Math.max(0, Math.min(1, value));
    // Floor (never round a sub-threshold score up to the next integer) so an
    // AUTHENTIC verdict can never display as "REAL • 45%" when threshold=0.45/0.5.
    return " • " + String(Math.floor(clamped * 100)) + "%";
  }

  function formatForensicsCorr(corr) {
    var value = Number(corr);
    return Number.isFinite(value) ? " • " + value.toFixed(2) : "";
  }

  function triggerDoomLightning() {
    var overlay = document.getElementById("doomLightningOverlay");
    if (!overlay) return;
    overlay.classList.remove("active");
    void overlay.offsetWidth;
    overlay.classList.add("active");
    window.setTimeout(function () {
      overlay.classList.remove("active");
    }, 2000);
  }

  // Fire the verdict-locked lightning at most once per scan: on the first
  // terminal forensics status or on scan completion, never on polls.
  function maybeFireLightning() {
    if (state.lightningFiredForScan) {
      return;
    }
    state.lightningFiredForScan = true;
    triggerDoomLightning();
  }

  function renderVerdictReport(timeline, meta) {
    var updatedAt = meta && Number(meta.updatedAt) ? Number(meta.updatedAt) : Date.now();
    if (state.resultUpdatedAt && updatedAt < state.resultUpdatedAt) {
      return;
    }
    state.resultUpdatedAt = updatedAt;
    state.lastTimeline = timeline || null;
    var panel = els.verdictReportPanel;
    var pill = els.verdictSummaryPill;
    var list = els.verdictReportList;
    if (!panel || !pill || !list) {
      return;
    }
    var triggers = (timeline && Array.isArray(timeline.triggers)) ? timeline.triggers : [];
    var df = (timeline && timeline.deepfake_analysis) || {};
    var dfVerdict = String(df.verdict || "").toUpperCase();

    var hasFalse = triggers.some(function (t) { return t.verdict === "FALSE"; });
    var hasMisleading = triggers.some(function (t) {
      return t.verdict === "MISLEADING" || t.verdict === "OUT_OF_CONTEXT";
    });
    var hasVerified = triggers.some(function (t) { return t.verdict === "VERIFIED"; });
    var hasDeepfakeTrigger = triggers.some(function (t) {
      return t && t.kind === "deepfake" &&
        (t.verdict === "FALSE" || t.verdict === "MISLEADING" || t.verdict === "OUT_OF_CONTEXT");
    });
    var dfStatus = String(df.status || "").toUpperCase();
    // DISABLED/SKIPPED fact-check-mode placeholders never count as forensics.
    var isDeepfake =
      hasDeepfakeTrigger ||
      (dfStatus !== "SKIPPED" &&
        dfVerdict !== "DISABLED_FOR_FACTCHECK_MODE" &&
        (dfVerdict === "DEEPFAKE_DETECTED" || dfVerdict === "SUSPICIOUS_MANIPULATION"));
    var isDeepfakePipeline =
      (timeline && timeline.pipeline === "deepfake") ||
      dfVerdict === "AUTHENTIC" ||
      dfVerdict === "NO_FACE_DETECTED" ||
      (isDeepfake && !triggers.some(function (t) { return t && t.kind !== "deepfake"; }));
    state.resultIsDeepfake = Boolean(isDeepfake || isDeepfakePipeline);

    if (hasFalse || isDeepfake) {
      pill.textContent = isDeepfake ? "DEEPFAKE / FALSE" : "FALSE CLAIMS";
      pill.dataset.kind = "danger";
    } else if (hasMisleading) {
      pill.textContent = "MISLEADING";
      pill.dataset.kind = "danger";
    } else if (hasVerified) {
      pill.textContent = "VERIFIED TRUE";
      pill.dataset.kind = "safe";
    } else if (isDeepfakePipeline && dfVerdict === "NO_FACE_DETECTED") {
      pill.textContent = "NO FACE DETECTED";
      pill.dataset.kind = "safe";
    } else if (isDeepfakePipeline && dfStatus === "COMPLETED") {
      pill.textContent = "NO DEEPFAKE FOUND";
      pill.dataset.kind = "safe";
    } else {
      pill.textContent = "NO FLAGGED CLAIMS";
      pill.dataset.kind = "safe";
    }

    setHeroTone(pill.dataset.kind === "danger" ? "danger" : "safe");
    var hasDeepfakeResult = isDeepfakePipeline || isDeepfake ||
      (dfStatus !== "" && dfStatus !== "SKIPPED" && dfVerdict !== "DISABLED_FOR_FACTCHECK_MODE");
    setForensicsVisible(hasDeepfakeResult);
    if (els.heroVerdictTitle) {
      els.heroVerdictTitle.textContent = isDeepfake
        ? "Heads up! Deepfake detected!"
        : (hasFalse || hasMisleading)
          ? "Hold on! Misleading claims found!"
          : "Woohoo! This video checks out!";
    }
    if (els.heroVerdictSummary) {
      if (triggers.length) {
        els.heroVerdictSummary.textContent =
          "We checked " + triggers.length + " claim" + (triggers.length === 1 ? "" : "s") + " across this video";
      } else {
        var heroSummary = df.plain_reason || df.reason || "No claims flagged in this video.";
        els.heroVerdictSummary.textContent = String(heroSummary);
      }
    }
    // Timeline just changed: make sure the result-bar pill holds the right
    // button even if setBusy(false) ran before this render (background scans).
    var resultPhaseApp = document.getElementById("app");
    placeActionButtons(resultPhaseApp ? resultPhaseApp.dataset.phase : "result");
    if (!state.busy) {
      if (els.scanBtnLabel) {
        els.scanBtnLabel.textContent = currentResultIsDeepfake() ? "Scan the facts \u2192" : "Scan again \u2192";
      }
      if (els.deepfakeBtnLabel) {
        els.deepfakeBtnLabel.textContent = currentResultIsDeepfake() ? "Scan Face Again \u2192" : "Deepfake Detection \u2192";
      }
    }
    renderResultChips();

    list.textContent = "";
    if (!triggers.length) {
      var empty = document.createElement("div");
      empty.className = "verdict-item";
      if (isDeepfakePipeline && df.plain_verdict) {
        empty.textContent = String(df.plain_verdict) + (df.plain_reason ? " \u2014 " + String(df.plain_reason) : "") +
          (Array.isArray(df.forensic_tags) && df.forensic_tags.length ? " [" + df.forensic_tags.join(" \u00b7 ") + "]" : "");
      } else if (isDeepfakePipeline) {
        if (dfVerdict === "NO_FACE_DETECTED") {
          empty.textContent = "No clear face was found in the sampled video windows, so deepfake detection is inconclusive.";
        } else if (dfVerdict === "SUSPICIOUS_MANIPULATION") {
          empty.textContent = "Suspicious manipulation signals were flagged, but the score is below the checkpoint threshold, so no checkpoint was armed.";
        } else if (dfVerdict === "AUTHENTIC") {
          empty.textContent = "No deepfake artifacts were detected in the sampled faces.";
        } else {
          empty.textContent = "No deepfake manipulation was flagged in the sampled video windows.";
        }
      } else {
        empty.textContent = "No checkable or misleading claims were flagged in this video.";
      }
      list.appendChild(empty);
    } else {
      var renderTriggerCard = function (t) {
        var item = document.createElement("div");
        item.className = "verdict-item";

        var top = document.createElement("div");
        top.className = "verdict-item-top";

        var tag = document.createElement("span");
        tag.className = "verdict-item-tag";
        tag.textContent = String(t.verdict || "INFO").replace(/_/g, " ");
        if (t.verdict === "FALSE" || t.verdict === "MISLEADING" || t.verdict === "OUT_OF_CONTEXT") {
          tag.dataset.kind = "danger";
        }

        var tm = document.createElement("span");
        tm.className = "verdict-item-time";
        var sec = Math.max(0, Math.round(Number(t.trigger_sec || 0)));
        var mins = Math.floor(sec / 60);
        var rem = sec % 60;
        tm.textContent = mins + ":" + (rem < 10 ? "0" : "") + rem;

        top.appendChild(tag);
        if (t.badge_tag) {
          var badgeChip = document.createElement("span");
          badgeChip.className = "df-chip" + (t.verdict === "VERIFIED" ? " is-safe" : " is-risk");
          badgeChip.textContent = String(t.badge_tag);
          top.appendChild(badgeChip);
        }
        top.appendChild(tm);
        item.appendChild(top);

        var hl = document.createElement("div");
        hl.className = "verdict-item-headline";
        hl.textContent = t.headline || t.claim || "Claim";
        item.appendChild(hl);

        if (t.explanation) {
          var exp = document.createElement("div");
          exp.className = "verdict-item-exp";
          exp.textContent = t.explanation;
          item.appendChild(exp);
        }

        if (Array.isArray(t.sources) && t.sources.length) {
          var srcs = document.createElement("div");
          srcs.className = "verdict-item-sources";
          var validSources = [];
          t.sources.forEach(function (s) {
            var safeUrl = s ? safeHttpUrl(s.url) : null;
            if (safeUrl) validSources.push({ title: s.title, url: safeUrl });
          });
          validSources.slice(0, 2).forEach(function (s) {
            var a = document.createElement("a");
            a.href = s.url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = "SOURCE OF TRUTH: " + (s.title || s.url);
            srcs.appendChild(a);
          });
          if (srcs.childNodes.length) {
            item.appendChild(srcs);
          }
        }
        return item;
      };

      var initialCount = 2;
      triggers.slice(0, initialCount).forEach(function (t) {
        list.appendChild(renderTriggerCard(t));
      });

      if (triggers.length > initialCount) {
        var moreBtn = document.createElement("button");
        moreBtn.type = "button";
        moreBtn.className = "verdict-load-more";
        moreBtn.textContent = "Load More (" + (triggers.length - initialCount) + ") \u00b7 Swipe to View All";
        moreBtn.addEventListener("click", function () {
          moreBtn.remove();
          triggers.slice(initialCount).forEach(function (t) {
            list.appendChild(renderTriggerCard(t));
          });
        });
        list.appendChild(moreBtn);
      }
    }
    panel.hidden = false;
  }

  // FLOAT widget: injected into the page via scripting.executeScript({func}).
  // Must stay fully self-contained (page globals only) and build every node
  // with createElement/textContent -- zero HTML-string sinks, Trusted Types safe on
  // YouTube, X, and Instagram.
  function mountDraggableDoomWidget(timeline) {
    function doomSafeHttpUrl(value) {
      if (typeof value !== "string") return null;
      var raw = value.trim();
      if (!raw) return null;
      try {
        var parsed = new URL(raw);
        if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
        return parsed.href;
      } catch (error) {
        return null;
      }
    }
    var oldFloat = document.getElementById("doomfilter-floating-widget") || document.getElementById("doomfilter-float-widget");
    if (oldFloat) {
      try { if (typeof oldFloat.__doomCleanup === "function") oldFloat.__doomCleanup(); } catch (error) { /* ignore */ }
      oldFloat.remove();
    }

    var box = document.createElement("div");
    box.id = "doomfilter-floating-widget";
    Object.assign(box.style, {
      position: "fixed",
      top: "24px",
      right: "24px",
      width: "360px",
      zIndex: "2147483647",
      background: "rgba(7, 9, 11, 0.94)",
      color: "#F5F5F7",
      border: "1px solid rgba(34, 197, 94, 0.5)",
      borderRadius: "14px",
      boxShadow: "inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 0 32px rgba(34, 197, 94, 0.22), 0 18px 42px rgba(0, 0, 0, 0.75)",
      fontFamily: "system-ui, -apple-system, sans-serif",
      fontSize: "12.5px",
      lineHeight: "1.45",
      overflow: "visible"
    });

    var fx = document.createElement("div");
    Object.assign(fx.style, {
      position: "absolute",
      inset: "0",
      borderRadius: "14px",
      pointerEvents: "none",
      background: "radial-gradient(circle at 50% 35%, rgba(34, 197, 94, 0.30), rgba(7, 9, 11, 0.85) 75%)",
      transition: "opacity 0.6s ease-out",
      opacity: "1",
      zIndex: "2"
    });
    box.appendChild(fx);
    setTimeout(function () {
      fx.style.opacity = "0";
      setTimeout(function () { if (fx.parentNode) fx.remove(); }, 650);
    }, 1400);

    var head = document.createElement("div");
    Object.assign(head.style, {
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      padding: "10px 14px",
      background: "rgba(255, 255, 255, 0.04)",
      borderBottom: "1px solid rgba(255, 255, 255, 0.12)",
      borderRadius: "14px 14px 0 0",
      cursor: "move",
      userSelect: "none"
    });

    var title = document.createElement("strong");
    title.textContent = "DOOMFILTER \u00b7 PORTABLE SHIELD (DRAG ME)";
    title.style.color = "#22c55e";
    title.style.fontSize = "11px";
    title.style.letterSpacing = "0.08em";

    var closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.textContent = "\u00d7";
    closeBtn.setAttribute("aria-label", "Close widget");
    Object.assign(closeBtn.style, {
      background: "transparent",
      border: "none",
      color: "rgba(245, 245, 247, 0.6)",
      fontSize: "18px",
      cursor: "pointer",
      lineHeight: "1"
    });
    closeBtn.addEventListener("click", function () {
      try { if (typeof box.__doomCleanup === "function") box.__doomCleanup(); } catch (error) { /* ignore */ }
      box.remove();
    });

    head.appendChild(title);
    head.appendChild(closeBtn);
    box.appendChild(head);

    var body = document.createElement("div");
    Object.assign(body.style, {
      padding: "12px 14px",
      display: "flex",
      flexDirection: "column",
      gap: "8px"
    });

    var triggers = (timeline && Array.isArray(timeline.triggers)) ? timeline.triggers : [];
    var df = (timeline && timeline.deepfake_analysis) || {};
    var dfStatus = String(df.status || "NOT RUN").toUpperCase();
    var dfVerdict = String(df.verdict || "UNKNOWN").toUpperCase();
    var scoreStr = (typeof df.deepfake_score === "number" && dfStatus === "COMPLETED")
      ? (Math.floor(Math.max(0, Math.min(1, df.deepfake_score)) * 100) + "%")
      : "\u2014";
    var hasDeepfakeResult =
      dfStatus !== "SKIPPED" &&
      dfVerdict !== "DISABLED_FOR_FACTCHECK_MODE" &&
      dfStatus !== "NOT RUN";

    if (hasDeepfakeResult) {
      var dfRow = document.createElement("div");
      dfRow.textContent = "Deepfake Forensics: " + dfVerdict.replace(/_/g, " ") + " (" + scoreStr + ")";
      dfRow.style.color = dfVerdict === "DEEPFAKE_DETECTED" || dfVerdict === "SUSPICIOUS_MANIPULATION" ? "#FB7185" : "#22c55e";
      dfRow.style.fontWeight = "600";
      body.appendChild(dfRow);
      if (df.plain_reason) {
        var dfPlain = document.createElement("div");
        dfPlain.textContent = String(df.plain_reason);
        dfPlain.style.color = "rgba(245, 245, 247, 0.85)";
        body.appendChild(dfPlain);
      }
      if (Array.isArray(df.forensic_tags) && df.forensic_tags.length) {
        var dfTags = document.createElement("div");
        dfTags.textContent = df.forensic_tags.join(" \u00b7 ");
        dfTags.style.color = "rgba(245, 245, 247, 0.7)";
        dfTags.style.fontSize = "11px";
        dfTags.style.letterSpacing = "0.06em";
        body.appendChild(dfTags);
      }
    }

    if (!triggers.length) {
      var none = document.createElement("div");
      none.textContent =
        timeline && timeline.pipeline === "deepfake"
          ? "No deepfake manipulation flagged."
          : "No false or misleading claims flagged.";
      none.style.color = "rgba(245, 245, 247, 0.6)";
      body.appendChild(none);
    } else {
      triggers.forEach(function (t) {
        var card = document.createElement("div");
        Object.assign(card.style, {
          padding: "8px 10px",
          borderRadius: "8px",
          background: "rgba(255, 255, 255, 0.04)",
          border: "1px solid rgba(255, 255, 255, 0.12)"
        });
        var tag = document.createElement("div");
        tag.textContent = "[" + String(t.verdict || "INFO") + "] " + (t.headline || "");
        tag.style.fontWeight = "700";
        tag.style.color = (t.verdict === "VERIFIED") ? "#22c55e" : "#FB7185";
        card.appendChild(tag);

        if (t.explanation) {
          var exp = document.createElement("div");
          exp.textContent = t.explanation;
          exp.style.color = "#F5F5F7";
          exp.style.marginTop = "3px";
          card.appendChild(exp);
        }
        if (Array.isArray(t.sources) && t.sources.length) {
          var validFloatSources = [];
          t.sources.forEach(function (s) {
            var safeUrl = s ? doomSafeHttpUrl(s.url) : null;
            if (safeUrl) validFloatSources.push({ title: s.title, url: safeUrl });
          });
          validFloatSources.slice(0, 2).forEach(function (s) {
            var srcLink = document.createElement("a");
            srcLink.href = s.url;
            srcLink.target = "_blank";
            srcLink.rel = "noopener noreferrer";
            srcLink.textContent = "SOURCE OF TRUTH: " + (s.title || s.url);
            Object.assign(srcLink.style, {
              display: "inline-block",
              marginTop: "6px",
              marginRight: "6px",
              padding: "5px 8px",
              borderRadius: "6px",
              background: "rgba(34, 197, 94, 0.12)",
              border: "1px solid rgba(34, 197, 94, 0.45)",
              color: "#22c55e",
              fontSize: "12.5px",
              fontWeight: "700",
              textDecoration: "none"
            });
            card.appendChild(srcLink);
          });
        }
        body.appendChild(card);
      });
    }
    box.appendChild(body);
    document.body.appendChild(box);

    var dragging = false;
    var offsetX = 0;
    var offsetY = 0;
    head.addEventListener("mousedown", function (e) {
      if (e.target === closeBtn) return;
      dragging = true;
      var rect = box.getBoundingClientRect();
      offsetX = e.clientX - rect.left;
      offsetY = e.clientY - rect.top;
      box.style.right = "auto";
      box.style.bottom = "auto";
      box.style.left = rect.left + "px";
      box.style.top = rect.top + "px";
    });
    function onDragMove(e) {
      if (!dragging) return;
      var x = Math.max(8, Math.min(window.innerWidth - box.offsetWidth - 8, e.clientX - offsetX));
      var y = Math.max(8, Math.min(window.innerHeight - 48, e.clientY - offsetY));
      box.style.left = x + "px";
      box.style.top = y + "px";
    }
    function onDragEnd() {
      dragging = false;
    }
    document.addEventListener("mousemove", onDragMove);
    document.addEventListener("mouseup", onDragEnd);
    box.__doomCleanup = function () {
      document.removeEventListener("mousemove", onDragMove);
      document.removeEventListener("mouseup", onDragEnd);
    };
  }

  function renderForensics(analysis) {
    if (!els.forensicsPanel) {
      return;
    }
    if (!analysis || typeof analysis !== "object") {
      resetForensics();
      return;
    }
    state.lastDeepfakeAnalysis = analysis;
    var status = String(analysis.status || "").toUpperCase();
    var verdict = String(analysis.verdict || "").toUpperCase();
    var lipStatus = String(analysis.lip_sync_status || "").toUpperCase();
    var score = Number(analysis.deepfake_score);
    // Trust the backend verdict (the single source of truth); never invent a
    // second, conflicting threshold in the UI (that caused "REAL • 45%").
    var risk =
      verdict === "DEEPFAKE_DETECTED" ||
      verdict === "SUSPICIOUS_MANIPULATION";
    els.forensicsPanel.dataset.state = status ? status.toLowerCase() : "unknown";
    els.forensicsPanel.dataset.risk = risk ? "true" : "false";
    // Fact-check placeholders (SKIPPED / DISABLED_FOR_FACTCHECK_MODE) and
    // empty analysis are not deepfake results: keep the panel hidden.
    setForensicsVisible(
      status === "COMPLETED" || status === "RUNNING" || status === "FAILED" ||
      (verdict !== "" && verdict !== "UNKNOWN" && verdict !== "DISABLED_FOR_FACTCHECK_MODE")
    );

    var stateText = verdict && verdict !== "UNKNOWN" ? verdict.replace(/_/g, " ") : status || "NOT RUN";
    els.forensicsState.textContent = stateText;

    if (status === "FAILED" || status === "SKIPPED" || verdict === "UNKNOWN") {
      els.faceIntegrityValue.textContent = "\u2014";
      els.faceIntegrityValue.dataset.kind = "unknown";
    } else if (verdict === "NO_FACE_DETECTED") {
      els.faceIntegrityValue.textContent = "NO FACE";
      els.faceIntegrityValue.dataset.kind = "unknown";
    } else if (Number.isFinite(score)) {
      els.faceIntegrityValue.textContent = (risk ? "DEEPFAKE RISK" : "REAL") + formatForensicsPercent(score);
      els.faceIntegrityValue.dataset.kind = risk ? "risk" : "real";
    } else if (verdict === "AUTHENTIC") {
      els.faceIntegrityValue.textContent = "REAL";
      els.faceIntegrityValue.dataset.kind = "real";
    } else {
      els.faceIntegrityValue.textContent = "—";
      els.faceIntegrityValue.dataset.kind = "unknown";
    }

    if (lipStatus === "LIP_SYNC_MISMATCH") {
      els.lipSyncValue.textContent = "MISMATCH" + formatForensicsCorr(analysis.lip_sync_correlation);
      els.lipSyncValue.dataset.kind = "mismatch";
    } else if (lipStatus === "SYNCED") {
      els.lipSyncValue.textContent = "SYNCED" + formatForensicsCorr(analysis.lip_sync_correlation);
      els.lipSyncValue.dataset.kind = "synced";
    } else if (lipStatus === "NO_SPEECH") {
      els.lipSyncValue.textContent = "NO SPEECH";
      els.lipSyncValue.dataset.kind = "unknown";
    } else {
      els.lipSyncValue.textContent = "—";
      els.lipSyncValue.dataset.kind = "unknown";
    }
    renderForensicTags(analysis);
    setHeroTone(risk ? "danger" : "safe");
    renderResultChips();
    if (risk) {
      els.forensicsPanel.dataset.risk = "true";
    }
    // SKIPPED (fact-check-only mode placeholder) must not fire lightning
    // mid-scan; completion paths call maybeFireLightning() explicitly.
    if (status === "COMPLETED") {
      maybeFireLightning();
    }
    if (els.faceDot) {
      els.faceDot.dataset.kind = els.faceIntegrityValue.dataset.kind || "unknown";
    }
    if (els.lipDot) {
      els.lipDot.dataset.kind = els.lipSyncValue.dataset.kind || "unknown";
    }
  }

  function syncControls() {
    var info = state.tabInfo;
    var scanning = state.busy && state.activeAction === "scan";
    // While any run is active the Scan button becomes Cancel Scan (in the
    // scanning hero), so it must stay enabled for both scan and deepfake;
    // the deepfake action still waits for the run to finish.
    els.scanBtn.disabled = !state.busy && !info.scanSupported;
    els.deepfakeBtn.disabled = state.busy || !(info.deepfakeSupported || info.scanSupported);
    if (els.floatBtn) {
      els.floatBtn.disabled = !state.lastTimeline;
    }

    els.scanBtn.title = info.scanSupported
      ? scanning
        ? "Click to cancel the running scan"
        : state.busy
          ? "Working…"
          : "Fact-check claims in this video with live web search and arm checkpoints"
      : info.detail;
    els.deepfakeBtn.title = info.deepfakeSupported || info.scanSupported
      ? state.busy
        ? "Working…"
        : "Run deepfake face and lip-sync forensics on this video"
      : info.detail;
  }

  function setScanProgress(part, total, armed) {
    if (!els.scanProgress) {
      return;
    }
    var partNum = Number(part);
    var totalNum = Number(total);
    els.scanProgress.classList.remove("is-indeterminate");
    if (Number.isFinite(partNum) && Number.isFinite(totalNum) && totalNum > 0) {
      var pct = Math.min(100, Math.max(4, (partNum / totalNum) * 100));
      els.scanProgress.style.width = pct + "%";
      if (els.scanBtn) {
        els.scanBtn.classList.add("is-armed");
      }
      if (els.scanBtnLabel) {
        els.scanBtnLabel.textContent =
          "PART " + partNum + "/" + totalNum + " \u00b7 " + (Number(armed) || 0) + " ARMED \u2715 Cancel";
      }
    }
  }

  function resetScanProgress() {
    if (els.scanProgress) {
      els.scanProgress.classList.remove("is-indeterminate");
      els.scanProgress.style.width = "0";
    }
    if (els.scanBtn) {
      els.scanBtn.classList.remove("is-armed");
    }
  }

  function resetDeepfakeProgress() {
    if (els.deepfakeProgress) {
      els.deepfakeProgress.classList.remove("is-indeterminate");
      els.deepfakeProgress.style.width = "0";
    }
    if (els.deepfakeBtn) {
      els.deepfakeBtn.classList.remove("is-armed");
    }
  }

  function setBusy(busy, action) {
    state.busy = Boolean(busy);
    if (!state.busy) {
      state.scanLaunchInFlight = false;
    }
    state.activeAction = state.busy ? action || null : null;
    var scanning = state.busy && action === "scan";
    var detecting = state.busy && action === "deepfake";
    els.scanBtn.classList.toggle("is-busy", scanning);
    els.deepfakeBtn.classList.toggle("is-busy", detecting);
    els.scanBtn.setAttribute("aria-busy", scanning ? "true" : "false");
    els.deepfakeBtn.setAttribute("aria-busy", detecting ? "true" : "false");
    if (state.busy) {
      state.lightningFiredForScan = false;
    }
    if (scanning && els.scanProgress) {
      els.scanProgress.classList.add("is-indeterminate");
    } else if (!state.busy) {
      resetScanProgress();
    }
    if (detecting && els.deepfakeProgress) {
      els.deepfakeProgress.classList.add("is-indeterminate");
    } else if (!state.busy) {
      resetDeepfakeProgress();
    }
    var phase = state.busy ? "scanning" : (state.lastTimeline || state.lastDeepfakeAnalysis ? "result" : "idle");
    var busyDeepfake = phase === "result" && currentResultIsDeepfake();
    if (scanning || detecting) {
      els.scanBtnLabel.textContent = "Cancel Scan";
    } else if (busyDeepfake) {
      els.scanBtnLabel.textContent = "Scan the facts \u2192";
    } else if (phase === "result") {
      els.scanBtnLabel.textContent = "Scan again \u2192";
    } else {
      els.scanBtnLabel.textContent = "Scan the facts";
    }
    if (state.busy && action === "scan") {
      setForensicsVisible(false);
    }
    setPopupPhase(phase);
    if (scanning || detecting) {
      if (typeof els.scanBtn.setAttribute === "function") els.scanBtn.setAttribute("aria-label", "Cancel active scan");
    } else if (typeof els.scanBtn.removeAttribute === "function") {
      els.scanBtn.removeAttribute("aria-label");
    }
    els.deepfakeBtnLabel.textContent = detecting ? "Detecting…" : (busyDeepfake ? "Scan Face Again \u2192" : (phase === "result" ? "Deepfake Detection \u2192" : "Deepfake Detection"));
    syncControls();
  }

  function applyToggleUI(enabled) {
    var isOn = Boolean(enabled);
    els.autoPauseToggle.checked = isOn;
    els.autoPauseToggle.setAttribute("aria-checked", isOn ? "true" : "false");
    els.toggleState.textContent = isOn ? "ON" : "OFF";
    els.toggleState.dataset.on = isOn ? "true" : "false";
    els.toggleRow.dataset.enabled = isOn ? "true" : "false";
  }

  function cleanTabTitle(tab, rawUrl) {
    var title = tab && typeof tab.title === "string" ? tab.title.trim() : "";
    title = title
      .replace(/\s*-\s*YouTube\s*$/i, "")
      .replace(/\s*\/\s*X\s*$/i, "")
      .trim();
    if (title) {
      return title;
    }
    try {
      var videoId = extractYouTubeId(new URL(rawUrl));
      if (videoId) {
        return "Video " + videoId;
      }
    } catch (error) {
      /* fall through to the raw URL below */
    }
    return rawUrl || "No URL available for this tab.";
  }

  // Prompt-context title: tab.title with platform suffixes stripped,
  // whitespace collapsed, capped. Empty string when the tab has no title.
  function cleanVideoTitle(tab) {
    var title = tab && typeof tab.title === "string" ? tab.title : "";
    title = title
      .replace(/\s+/g, " ")
      .replace(/\s*-\s*YouTube\s*$/i, "")
      .replace(/\s*\/\s*X\s*$/i, "")
      .trim();
    return title ? title.slice(0, 300) : "";
  }

  // Live Pipeline Feed: rebuild rows from persisted step state (DOM APIs
  // only). Running = pulsing emerald glyph, done = green check, warn =
  // crimson/silver bang (never warm-toned). Timestamps are M:SS.
  function renderPipelineSteps(steps) {
    if (!els.pipelineLog) {
      return;
    }
    var list = Array.isArray(steps) ? steps : [];
    if (!list.length) {
      els.pipelineLog.textContent = "";
      if (els.pipelineFeed) {
        els.pipelineFeed.hidden = true;
      }
      return;
    }
    if (els.pipelineFeed) {
      els.pipelineFeed.hidden = false;
    }
    els.pipelineLog.textContent = "";
    list.forEach(function (step) {
      var status = String((step && step.status) || "done");
      var row = document.createElement("div");
      row.className = "pipeline-step";
      row.dataset.status = status;
      var glyph = document.createElement("span");
      glyph.className = "pipeline-glyph";
      glyph.setAttribute("aria-hidden", "true");
      glyph.textContent = status === "running" ? "\u27F3" : status === "warn" ? "!" : "\u2713";
      var msg = document.createElement("span");
      msg.className = "pipeline-msg";
      msg.textContent = String((step && step.message) || "");
      var stamp = document.createElement("span");
      stamp.className = "pipeline-time";
      stamp.textContent = formatTime(Number(step && step.elapsed_sec) || 0);
      row.appendChild(glyph);
      row.appendChild(msg);
      row.appendChild(stamp);
      els.pipelineLog.appendChild(row);
    });
    els.pipelineLog.scrollTop = els.pipelineLog.scrollHeight;
  }

  function updatePreviewThumbnail(rawUrl) {
    if (!els.videoPreviewImg) {
      return;
    }
    var videoId = null;
    try {
      videoId = extractYouTubeId(new URL(rawUrl));
    } catch (error) {
      videoId = null;
    }
    if (videoId) {
      els.videoPreviewImg.src = "https://i.ytimg.com/vi/" + encodeURIComponent(videoId) + "/hqdefault.jpg";
      els.videoPreviewImg.hidden = false;
      if (els.previewFallback) {
        els.previewFallback.hidden = true;
      }
    } else {
      els.videoPreviewImg.hidden = true;
      els.videoPreviewImg.removeAttribute("src");
      if (els.previewFallback) {
        els.previewFallback.hidden = false;
      }
      if (els.previewFallbackLabel) {
        els.previewFallbackLabel.textContent =
          state.tabInfo && state.tabInfo.platformLabel ? state.tabInfo.platformLabel + " preview unavailable" : "Video preview";
      }
    }
  }

  function renderTab() {
    var tab = state.activeTab;
    var rawUrl = tab && typeof tab.url === "string" ? tab.url : "";
    var cleanTitle = cleanTabTitle(tab, rawUrl);
    els.tabUrl.textContent = cleanTitle;
    els.tabUrl.title = rawUrl || "";
    if (els.resultFooterTitle) {
      els.resultFooterTitle.textContent = cleanTitle;
      els.resultFooterTitle.title = rawUrl || "";
    }
    if (els.resultSummaryText) {
      els.resultSummaryText.textContent = cleanTitle;
      els.resultSummaryText.title = rawUrl || "";
    }
    els.platformPill.textContent = state.tabInfo.platformLabel;
    els.platformPill.dataset.kind = state.tabInfo.platform;
    els.platformPill.dataset.ready = state.tabInfo.scanSupported ? "true" : "false";
    updatePreviewThumbnail(rawUrl);
  }

  function friendlyError(error) {
    if (!error) {
      return "Something went wrong.";
    }
    var code = error.code || "";
    var message = error.message || String(error);
    if (code === "inject" || code === "arm" || code === "offline" || code === "timeout" || code === "bad_response" || code.indexOf("http_") === 0) {
      return message;
    }
    if (/Failed to fetch|NetworkError|Load failed/i.test(message)) {
      return "Can't reach the DoomFilter backend. Start it with: cd backend && python main.py";
    }
    if (
      (state.tabInfo && (state.tabInfo.platform === "x" || state.tabInfo.platform === "instagram")) &&
      /transcript|caption|audio|yt-dlp|login|403|sign in/i.test(message) &&
      !/YTDLP_COOKIES_FROM_BROWSER/.test(message)
    ) {
      return (
        message +
        " X/Instagram audio may be blocked by a login wall \u2014 set YTDLP_COOKIES_FROM_BROWSER=chrome in backend/.env, " +
        "or use Detect Deepfake, which works directly on browser frames."
      );
    }
    return message;
  }

  // -------------------------------------------------------------------------
  // Backend requests
  // -------------------------------------------------------------------------

  async function requestJson(path, options, timeoutMs) {
    var controller = new AbortController();
    state.abortController = controller;
    var timedOut = false;
    var timer = setTimeout(function () {
      timedOut = true;
      try {
        controller.abort();
      } catch (error) {
        /* ignore */
      }
    }, timeoutMs);

    try {
      var response;
      try {
        var fetchOptions = Object.assign({}, options || {}, {
          signal: controller.signal,
          cache: "no-store"
        });
        if (state.apiKeyValue) {
          fetchOptions.headers = Object.assign({}, fetchOptions.headers || {}, {
            "X-API-Key": state.apiKeyValue
          });
        }
        response = await fetch(BACKEND_URL + path, fetchOptions);
      } catch (error) {
        if (error && error.name === "AbortError") {
          if (timedOut) {
            throw new RequestError("The backend took too long to respond. Try a shorter video or check the server.", "timeout");
          }
          throw new RequestError("Cancelled.", "aborted");
        }
        throw new RequestError("Can't reach the DoomFilter backend. Start it with: cd backend && python main.py", "offline");
      }

      var text = "";
      try {
        text = await response.text();
      } catch (error) {
        if (error && error.name === "AbortError") {
          throw error;
        }
        throw new RequestError("The backend response was interrupted.", "bad_response");
      }

      var data = null;
      if (text) {
        try {
          data = JSON.parse(text);
        } catch (error) {
          data = null;
        }
      }

      if (!response.ok) {
        var detail = data && typeof data === "object" ? data.detail : null;
        if (Array.isArray(detail)) {
          detail = detail
            .map(function (item) {
              if (item && typeof item === "object") {
                return item.msg || item.message || JSON.stringify(item);
              }
              return String(item);
            })
            .join("; ");
        } else if (detail && typeof detail === "object") {
          detail = detail.message || JSON.stringify(detail);
        }
        if (!detail) {
          detail = "Backend returned HTTP " + response.status + ".";
        }
        throw new RequestError(String(detail), "http_" + response.status);
      }

      if (!data || typeof data !== "object") {
        throw new RequestError("Backend returned an unreadable response.", "bad_response");
      }
      return data;
    } catch (error) {
      if (error instanceof RequestError) {
        throw error;
      }
      if (error && error.name === "AbortError") {
        if (timedOut) {
          throw new RequestError("The backend took too long to respond. Try a shorter video or check the server.", "timeout");
        }
        throw new RequestError("Cancelled.", "aborted");
      }
      throw new RequestError(
        "The request to the DoomFilter backend failed: " + (error && error.message ? error.message : "unknown error"),
        "network"
      );
    } finally {
      clearTimeout(timer);
      if (state.abortController === controller) {
        state.abortController = null;
      }
    }
  }

  // -------------------------------------------------------------------------
  // Content script injection / arming
  // -------------------------------------------------------------------------

  async function ensureContentScript(tabId) {
    if (!ext.scripting || !ext.tabs) {
      throw new RequestError("This browser does not expose the Manifest V3 scripting API.", "inject");
    }

    // Static content scripts already run on supported video sites; ask them first.
    try {
      var pong = await ext.tabs.sendMessage(tabId, { type: "DOOMFILTER_PING" });
      if (pong && pong.ok) {
        return;
      }
    } catch (error) {
      /* Not injected yet (or a page outside the static matches). Inject on demand. */
    }

    try {
      await ext.scripting.insertCSS({ target: { tabId: tabId }, files: ["overlay.css"] });
      await ext.scripting.executeScript({
        target: { tabId: tabId },
        files: ["stickers.js", "roi_utils.js", "content.js"]
      });
    } catch (error) {
      var message = error && error.message ? error.message : String(error);
      if (/cannot access|chrome:\/\/|extensions gallery|web store|missing host permission|permission|not allowed|about:/i.test(message)) {
        throw new RequestError(
          "This page blocks extensions. Open a YouTube, X, or Instagram video and try again.",
          "inject"
        );
      }
      throw new RequestError("Could not inject the overlay script: " + message, "inject");
    }
  }

  async function armTab(tabId, timeline) {
    await ensureContentScript(tabId);
    var response;
    try {
      response = await ext.tabs.sendMessage(tabId, {
        type: "DOOMFILTER_ARM",
        timeline: timeline
      });
    } catch (error) {
      var message = error && error.message ? error.message : String(error);
      throw new RequestError("The overlay script did not respond. Reload the page and try again. (" + message + ")", "arm");
    }
    if (!response || !response.ok) {
      throw new RequestError(response && response.error ? response.error : "DoomFilter could not arm this page.", "arm");
    }
    return response;
  }

  // -------------------------------------------------------------------------
  // Extension-supplied transcript fallbacks
  //
  // Two best-effort rescue paths, adapted from live-fact-checker:
  // 1) signed YouTube timedtext fetched in the MAIN world from the freshest
  //    player-response caption track (trusted, full-length), and
  // 2) passively captured live captions from content.js (partial; backend
  //    uses these only after its own caption/Whisper paths fail).
  // The backend transcript remains primary; these only ride along in the
  // /analyze payload and are ignored when backend captions succeed.
  // -------------------------------------------------------------------------

  function sanitizeExtensionSegments(rawSegments) {
    if (!Array.isArray(rawSegments)) {
      return [];
    }
    var out = [];
    var seen = Object.create(null);
    rawSegments.forEach(function (item) {
      if (out.length >= 8000 || !item || typeof item !== "object") {
        return;
      }
      var start = Number(item.start);
      var end = Number(item.end);
      var text = String(item.text || "").replace(/\s+/g, " ").trim().slice(0, 1000);
      if (!Number.isFinite(start) || !text) {
        return;
      }
      if (start < 0) {
        start = 0;
      }
      if (!Number.isFinite(end) || end <= start) {
        end = start + 1;
      }
      var key = String(Math.round(start * 1000)) + "|" + String(Math.round(end * 1000)) + "|" + text.toLowerCase();
      if (seen[key]) {
        return;
      }
      seen[key] = true;
      out.push({ start: start, end: end, text: text });
    });
    out.sort(function (a, b) {
      return a.start - b.start || a.end - b.end;
    });
    return out;
  }

  // Self-contained page function: executeScript stringifies this function, so
  // it must not reference popup-scope helpers or variables.
  // 3-tier waterfall (8s ceiling enforced by caller):
  //   Tier 1a cached pot-sniffer body (~5ms) -> Tier 1b captured &pot= timedtext
  //   (auto-minting CC once for 1200ms if needed) -> Tier 2 get_transcript
  //   (SPA-staleness-guarded) -> caller falls back to Tier 3 live captions.
  // Always returns diagnostics; never throws.
  function extractYouTubeTimedtextInPage() {
    return (async function () {
      var failures = [];
      function fail(reason) {
        return { segments: [], source: "failed", debugReason: reason };
      }
      // Ephemeral in-page reuse: segments harvested for one video are held
      // on window.__doomfilterPageTranscript (no persistent storage) so a
      // same-video rescan returns instantly without re-opening YouTube's
      // transcript DOM. A different SPA videoId (or a page reload, which
      // wipes window state) invalidates the entry automatically.
      function pageTranscriptCache() {
        try {
          var cached = window.__doomfilterPageTranscript;
          if (
            cached &&
            cached.videoId &&
            cached.videoId === pageVideoId() &&
            Array.isArray(cached.segments) &&
            cached.segments.length >= 3
          ) {
            return cached;
          }
        } catch (cacheError) { /* fall through to live tiers */ }
        return null;
      }
      function rememberPageTranscript(segments) {
        try {
          if (segments && segments.length >= 3) {
            window.__doomfilterPageTranscript = {
              videoId: pageVideoId(),
              segments: segments
            };
          }
        } catch (rememberError) { /* cache is best-effort only */ }
      }
      function pageVideoId() {
        try {
          var v = new URLSearchParams(window.location.search).get("v");
          if (v) {
            return v;
          }
          var m = /^\/(?:shorts|live|embed)\/([^/]+)/.exec(window.location.pathname || "");
          return m ? m[1] : "";
        } catch (error) {
          return "";
        }
      }
      function parseTimedtextBody(body) {
        var rows = [];
        var trimmed = String(body || "").trim();
        if (trimmed[0] === "{") {
          var data = JSON.parse(body);
          var events = data.events || [];
          for (var e = 0; e < events.length; e += 1) {
            var event = events[e];
            if (!event.segs) {
              continue;
            }
            var text = "";
            for (var s = 0; s < event.segs.length; s += 1) {
              text += event.segs[s].utf8 || event.segs[s].text || "";
            }
            text = text.replace(/\s+/g, " ").trim();
            if (!text) {
              continue;
            }
            var startSeconds = (Number(event.tStartMs) || 0) / 1000;
            var durationSeconds = (Number(event.dDurationMs) || 0) / 1000;
            rows.push({
              start: startSeconds,
              end: durationSeconds > 0 ? startSeconds + durationSeconds : null,
              text: text
            });
          }
        } else if (trimmed[0] === "<") {
          function xmlSeconds(value) {
            var raw = String(value || "0");
            var parsed = parseFloat(raw);
            if (!Number.isFinite(parsed)) {
              return 0;
            }
            return raw.indexOf(".") !== -1 ? parsed : parsed / 1000;
          }
          var decodeXmlText = function (value) {
            return String(value || "")
              .replace(/<[^>]+>/g, " ")
              .replace(/&#x([0-9a-fA-F]+);/g, function (m, h) { return String.fromCharCode(parseInt(h, 16)); })
              .replace(/&#(\d+);/g, function (m, d) { return String.fromCharCode(parseInt(d, 10)); })
              .replace(/&quot;/g, '"')
              .replace(/&apos;/g, "'")
              .replace(/&lt;/g, "<")
              .replace(/&gt;/g, ">")
              .replace(/&amp;/g, "&");
          };
          var attrValue = function (attrs, name) {
            var doubleQuoted = new RegExp(name + '="([^"]*)"').exec(attrs);
            if (doubleQuoted) return doubleQuoted[1];
            var singleQuoted = new RegExp(name + "='([^']*)'").exec(attrs);
            return singleQuoted ? singleQuoted[1] : "";
          };
          var xmlPattern = /<(p|text)([^>]*)>([\s\S]*?)<\/\1>/gi;
          var xmlMatch;
          while ((xmlMatch = xmlPattern.exec(body)) !== null) {
            var nodeText = decodeXmlText(xmlMatch[3]).replace(/\s+/g, " ").trim();
            if (!nodeText) {
              continue;
            }
            var attrs = xmlMatch[2] || "";
            var startValue = xmlSeconds(attrValue(attrs, "t") || attrValue(attrs, "start"));
            var durationValue = xmlSeconds(attrValue(attrs, "d") || attrValue(attrs, "dur"));
            rows.push({
              start: startValue,
              end: durationValue > 0 ? startValue + durationValue : null,
              text: nodeText
            });
          }
        }
        rows.sort(function (a, b) {
          return a.start - b.start;
        });
        return rows.map(function (row, index) {
          var end = row.end;
          if (end === null || end <= row.start) {
            var next = rows[index + 1];
            end = next && next.start > row.start ? next.start : row.start + 2;
          }
          return { start: row.start, end: end, text: row.text };
        });
      }
      function getTracks() {
        var playerResponse = null;
        var player = document.getElementById("movie_player");
        if (player && typeof player.getPlayerResponse === "function") {
          try {
            playerResponse = player.getPlayerResponse();
          } catch (playerError) {
            playerResponse = null;
          }
        }
        if (!playerResponse || !playerResponse.captions) {
          playerResponse = window.ytInitialPlayerResponse;
        }
        var tracks =
          playerResponse &&
          playerResponse.captions &&
          playerResponse.captions.playerCaptionsTracklistRenderer &&
          playerResponse.captions.playerCaptionsTracklistRenderer.captionTracks;
        return Array.isArray(tracks) ? tracks : [];
      }
      function pickPreferredTrack(tracks) {
        function trackScore(track) {
          var language = String(track.languageCode || "").toLowerCase();
          var kind = String(track.kind || "").toLowerCase();
          var score = 0;
          if (language === "en") {
            score = 100;
          } else if (language.indexOf("en-") === 0 || language.indexOf("en_") === 0) {
            score = 92;
          } else if (language === "hi") {
            score = 70;
          } else if (language.indexOf("hi-") === 0 || language.indexOf("hi_") === 0) {
            score = 62;
          }
          if (kind !== "asr") {
            score += 10;
          }
          if (track.baseUrl) {
            score += 1;
          }
          return score;
        }
        var best = null;
        var bestScore = -1;
        for (var i = 0; i < tracks.length; i += 1) {
          var score = trackScore(tracks[i]);
          if (score > bestScore) {
            bestScore = score;
            best = tracks[i];
          }
        }
        return best;
      }
      function collectPotCandidates(videoId, requirePot) {
        var urls = [];
        function consider(url) {
          var text = String(url || "");
          if (text.indexOf("/api/timedtext") === -1) {
            return;
          }
          if (text.indexOf("v=" + videoId) === -1) {
            return;
          }
          if (urls.indexOf(text) === -1) {
            urls.push(text);
          }
        }
        try {
          var sniffed = window.__doomfilterPotUrls && window.__doomfilterPotUrls[videoId];
          if (Array.isArray(sniffed)) {
            sniffed.forEach(function (entry) {
              consider(entry && entry.url);
            });
          }
        } catch (sniffError) { /* ignore */ }
        try {
          if (typeof performance !== "undefined" && performance.getEntriesByType) {
            var entries = performance.getEntriesByType("resource") || [];
            entries.forEach(function (entry) {
              consider(entry && entry.name);
            });
          }
        } catch (perfError) { /* ignore */ }
        if (requirePot === false) {
          return urls;
        }
        return urls.filter(function (url) {
          return url.indexOf("pot=") !== -1;
        });
      }
      function findTranscriptParams(node, depth, seen) {
        if (!node || typeof node !== "object" || depth > 22) {
          return null;
        }
        if (seen.indexOf(node) !== -1) {
          return null;
        }
        seen.push(node);
        if (node.getTranscriptEndpoint && typeof node.getTranscriptEndpoint.params === "string" && node.getTranscriptEndpoint.params) {
          return node.getTranscriptEndpoint.params;
        }
        var keys = Object.keys(node);
        for (var i = 0; i < keys.length; i += 1) {
          var found = findTranscriptParams(node[keys[i]], depth + 1, seen);
          if (found) {
            return found;
          }
        }
        return null;
      }
      function dataVideoId(data) {
        try {
          var endpoint = data && data.currentVideoEndpoint && data.currentVideoEndpoint.watchEndpoint;
          return (endpoint && endpoint.videoId) || "";
        } catch (error) {
          return "";
        }
      }
      function collectTranscriptSegments(node, out, depth) {
        if (!node || typeof node !== "object" || depth > 24) {
          return;
        }
        function captionTextOf(obj) {
          if (!obj || typeof obj !== "object") {
            return "";
          }
          var candidates = [obj.snippet, obj.text, obj.runs, obj.content];
          for (var c = 0; c < candidates.length; c += 1) {
            var cand = candidates[c];
            if (typeof cand === "string" && cand.trim()) {
              return cand.replace(/\s+/g, " ").trim();
            }
            if (Array.isArray(cand)) {
              var joined = cand.map(function (run) { return (run && (run.text || run.content)) || ""; }).join("");
              if (joined.trim()) {
                return joined.replace(/\s+/g, " ").trim();
              }
            } else if (cand && typeof cand === "object") {
              if (Array.isArray(cand.runs)) {
                var joinedRuns = cand.runs.map(function (run) { return (run && (run.text || run.content)) || ""; }).join("");
                if (joinedRuns.trim()) {
                  return joinedRuns.replace(/\s+/g, " ").trim();
                }
              }
              if (typeof cand.content === "string" && cand.content.trim()) {
                return cand.content.replace(/\s+/g, " ").trim();
              }
            }
          }
          return "";
        }
        function pushSegment(startValue, endValue, text) {
          if (!text || startValue === null || startValue === undefined || !Number.isFinite(Number(startValue))) {
            return;
          }
          var startSec = Number(startValue);
          var endSec = Number(endValue);
          // Recursion revisits payload children (renderer/vm objects match
          // the generic branch) — never emit the same segment twice.
          for (var d = 0; d < out.length; d += 1) {
            if (out[d].start === startSec && out[d].text === text) {
              return;
            }
          }
          out.push({
            start: startSec,
            end: Number.isFinite(endSec) && endSec > startSec ? endSec : startSec + 2,
            text: text
          });
        }
        if (node.transcriptSegmentRenderer) {
          var renderer = node.transcriptSegmentRenderer;
          var rendererText = captionTextOf(renderer);
          var startMs = Number(renderer.startMs);
          var endMs = Number(renderer.endMs);
          if (rendererText && Number.isFinite(startMs)) {
            pushSegment(startMs / 1000, Number.isFinite(endMs) ? endMs / 1000 : null, rendererText);
          }
        } else if (node.transcriptSegmentViewModel) {
          var viewModel = node.transcriptSegmentViewModel;
          var viewModelText = captionTextOf(viewModel);
          var viewModelStartMs = Number(viewModel.startMs);
          var viewModelStart = Number.isFinite(viewModelStartMs)
            ? viewModelStartMs / 1000
            : parseTranscriptPanelTimestamp(viewModel.timestampText || viewModel.startTimeText || viewModel.timestamp || "");
          var viewModelEndMs = Number(viewModel.endMs);
          if (viewModelText && viewModelStart !== null && viewModelStart !== undefined && Number.isFinite(Number(viewModelStart))) {
            pushSegment(Number(viewModelStart), Number.isFinite(viewModelEndMs) ? viewModelEndMs / 1000 : null, viewModelText);
          }
        } else if (Number.isFinite(Number(node.startMs)) && (node.snippet || node.text || node.runs)) {
          var genericText = captionTextOf(node);
          var genericStartMs = Number(node.startMs);
          var genericEndMs = Number(node.endMs);
          if (genericText) {
            pushSegment(genericStartMs / 1000, Number.isFinite(genericEndMs) ? genericEndMs / 1000 : null, genericText);
          }
        }
        var keys = Object.keys(node);
        for (var i = 0; i < keys.length; i += 1) {
          collectTranscriptSegments(node[keys[i]], out, depth + 1);
        }
      }

      function parseTranscriptPanelTimestamp(text) {
        var m = /(\d+):(\d{2})(?::(\d{2}))?/.exec(String(text || ""));
        if (!m) {
          return null;
        }
        if (m[3] !== undefined) {
          return Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
        }
        return Number(m[1]) * 60 + Number(m[2]);
      }
      function finishPanelSegments(segments, fallbackGap) {
        var sorted = segments.slice().sort(function (a, b) { return a.start - b.start; });
        var gap = Number(fallbackGap) || 4;
        for (var i = 0; i < sorted.length; i += 1) {
          var next = sorted[i + 1];
          if (!Number.isFinite(Number(sorted[i].end)) || sorted[i].end === null || sorted[i].end <= sorted[i].start) {
            sorted[i].end = next && next.start > sorted[i].start ? next.start : sorted[i].start + gap;
          }
        }
        return sorted;
      }
      function pairPanelLines(lines) {
        var out = [];
        var current = null;
        function flush(endAt) {
          if (current && current.text) {
            current.end = endAt === null || endAt === undefined ? null : endAt;
            out.push(current);
          }
          current = null;
        }
        (lines || []).forEach(function (line) {
          var raw = String(line || "").replace(/\s+/g, " ").trim();
          if (!raw) {
            return;
          }
          if (/^\d{1,2}:\d{2}(?::\d{2})?$/.test(raw)) {
            var onlyStart = parseTranscriptPanelTimestamp(raw);
            if (onlyStart !== null) {
              flush(onlyStart);
              current = { start: onlyStart, end: null, text: "" };
            }
            return;
          }
          var inline = /^(\d{1,2}:\d{2}(?::\d{2})?)\s+(.+)$/.exec(raw);
          if (inline) {
            var inlineStart = parseTranscriptPanelTimestamp(inline[1]);
            if (inlineStart !== null) {
              flush(inlineStart);
              current = { start: inlineStart, end: null, text: inline[2].trim() };
            }
            return;
          }
          if (current) {
            current.text = current.text ? current.text + " " + raw : raw;
          }
        });
        flush(null);
        return finishPanelSegments(out.filter(function (seg) { return seg.text; }), 4);
      }
      function findTranscriptPanel() {
        var selectors = [
          'ytd-engagement-panel-section-list-renderer[target-id*="transcript" i]',
          '[target-id="engagement-panel-searchable-transcript"]',
          "ytd-transcript-renderer",
          "macro-markers-panel-renderer"
        ];
        for (var i = 0; i < selectors.length; i += 1) {
          var el = null;
          try { el = document.querySelector(selectors[i]); } catch (error) { el = null; }
          if (el) {
            return el;
          }
        }
        return null;
      }
      function parseTranscriptPanelDom() {
        var panel = findTranscriptPanel();
        var rootNode = panel || document;
        // Strategy A (legacy rows)
        var legacyRows = rootNode.querySelectorAll("ytd-transcript-segment-renderer");
        var legacy = [];
        for (var r = 0; r < legacyRows.length; r += 1) {
          var row = legacyRows[r];
          var tsEl = row.querySelector(".segment-timestamp");
          var textEl = row.querySelector(".segment-text");
          var start = parseTranscriptPanelTimestamp(tsEl ? tsEl.textContent : "");
          var text = textEl ? String(textEl.textContent || "").replace(/\s+/g, " ").trim() : "";
          if (start !== null && text) {
            legacy.push({ start: start, end: null, text: text });
          }
        }
        if (legacy.length >= 3) {
          return finishPanelSegments(legacy, 2);
        }
        // Strategy B (2026 view-model rows)
        var vmRows = rootNode.querySelectorAll("transcript-segment-view-model");
        var viewModelSegments = [];
        for (var v = 0; v < vmRows.length; v += 1) {
          var vmRow = vmRows[v];
          var tsElB = null;
          var textElB = null;
          try { tsElB = vmRow.querySelector('[class*="timestamp" i], [aria-label*="seconds" i], .ytwTranscriptSegmentViewModelTimestamp'); } catch (error) { tsElB = null; }
          try { textElB = vmRow.querySelector('span[role="text"], .yt-core-attributed-string, yt-formatted-string'); } catch (error) { textElB = null; }
          var startB = parseTranscriptPanelTimestamp(tsElB ? tsElB.textContent : "");
          var textB = textElB ? String(textElB.textContent || "").replace(/\s+/g, " ").trim() : "";
          if (startB !== null && textB) {
            viewModelSegments.push({ start: startB, end: null, text: textB });
          } else {
            var rowInner = String(vmRow.innerText || vmRow.textContent || "");
            var pairedRow = pairPanelLines(rowInner.split(/\n+/));
            for (var p = 0; p < pairedRow.length; p += 1) {
              viewModelSegments.push(pairedRow[p]);
            }
          }
        }
        if (viewModelSegments.length >= 3) {
          return finishPanelSegments(viewModelSegments, 4);
        }
        // Strategy C (universal panel line pairing — survives YT renames)
        if (panel) {
          var paired = pairPanelLines(String(panel.innerText || "").split(/\n+/));
          if (paired.length >= 3) {
            return paired;
          }
          if (paired.length > viewModelSegments.length) {
            viewModelSegments = paired;
          }
        }
        return finishPanelSegments(viewModelSegments.length ? viewModelSegments : legacy, 4);
      }
      var lastPanelHarvestFailure = "";
      async function harvestTranscriptPanel(panelVideoId) {
        var savedY = window.scrollY || 0;
        var openedByUs = false;
        var harvestClassAdded = false;
        lastPanelHarvestFailure = "";
        // Hide every transcript engagement panel BEFORE touching the DOM so
        // the user never sees the native panel flash open (or stay open).
        // Keep NORMAL dimensions (400x600): shrinking the panel starves
        // YouTube's virtualized, IntersectionObserver-driven segment list
        // so rows never mount. Fully transparent + pointer-events:none
        // keeps it invisible with zero page layout shift.
        var hideStyle = null;
        try {
          hideStyle = document.createElement("style");
          hideStyle.id = "doomfilter-hide-transcript-style";
          hideStyle.textContent =
            'ytd-engagement-panel-section-list-renderer[target-id*="transcript"], ' +
            '#panels ytd-engagement-panel-section-list-renderer[visibility="ENGAGEMENT_PANEL_VISIBILITY_EXPANDED"] ' +
            '{ opacity: 0 !important; pointer-events: none !important; position: fixed !important; ' +
            'top: 0 !important; right: 0 !important; width: 400px !important; height: 600px !important; ' +
            'z-index: -9999 !important; }';
          (document.head || document.documentElement).appendChild(hideStyle);
        } catch (styleError) { /* class-based park below still applies */ }
        try {
          var existing = parseTranscriptPanelDom();
          if (existing.length >= 3) {
            // Panel already expanded with rows: read them immediately.
            // openedByUs stays false, so the finally block neither toggles
            // it closed nor touches YouTube's panel state.
            return existing;
          }
          document.documentElement.classList.add("doomfilter-transcript-harvest");
          harvestClassAdded = true;
          function findTranscriptButton() {
            return document.querySelector("ytd-video-description-transcript-section-renderer button")
              || document.querySelector('button[aria-label*="transcript" i]')
              || document.querySelector('button[aria-label*="Transcript" i]');
          }
          var button = findTranscriptButton();
          if (!button) {
            var expand = document.querySelector("#description #expand")
              || document.querySelector("ytd-text-inline-expander #expand")
              || document.querySelector("#expand");
            if (expand) {
              try { expand.click(); } catch (expandError) { /* ignore */ }
              await new Promise(function (resolve) { setTimeout(resolve, 300); });
              button = findTranscriptButton();
            }
          }
          if (!button) {
            lastPanelHarvestFailure = "panel-btn-missing";
            return [];
          }
          /* No scrollIntoView: harvest clicks programmatic-only so the page
             never visibly jumps while the hidden panel loads. */
          try {
            button.click();
            openedByUs = true;
          } catch (clickError) {
            lastPanelHarvestFailure = "panel-click-failed";
            return [];
          }
          var harvestDeadline = Date.now() + 3500;
          while (Date.now() < harvestDeadline) {
            var domSegments = parseTranscriptPanelDom();
            if (domSegments.length >= 3) {
              return domSegments;
            }
            var sniffed = window.__doomfilterTranscriptBodies && window.__doomfilterTranscriptBodies[panelVideoId];
            if (sniffed && sniffed.text) {
              try {
                var sniffedSegments = [];
                collectTranscriptSegments(JSON.parse(sniffed.text), sniffedSegments, 0);
                sniffedSegments.sort(function (a, b) { return a.start - b.start; });
                if (sniffedSegments.length >= 3) {
                  return sniffedSegments;
                }
              } catch (sniffError) { /* keep polling DOM */ }
            }
            await new Promise(function (resolve) { setTimeout(resolve, 100); });
          }
          var finalSegments = parseTranscriptPanelDom();
          if (finalSegments.length >= 3) {
            return finalSegments;
          }
          lastPanelHarvestFailure = finalSegments.length
            ? "panel-rows-timeout-3500ms"
            : "panel-rows-timeout-3500ms;panel-empty";
          return finalSegments;
        } finally {
          if (openedByUs) {
            // Close ONLY via YouTube's native close button(s). Never
            // force-mutate the panel's visibility attribute here: that
            // desyncs YouTube's Polymer state and breaks rescanning the
            // same video afterwards.
            var closeSelectors = [
              'button[aria-label*="Close transcript" i]',
              '#visibility-button button',
              'ytd-engagement-panel-title-header-renderer #visibility-button button'
            ];
            var clickedClose = {};
            closeSelectors.forEach(function (sel) {
              var buttons = [];
              try { buttons = Array.prototype.slice.call(document.querySelectorAll(sel)); } catch (selError) { buttons = []; }
              buttons.forEach(function (btn) {
                if (clickedClose[btn.__doomfilterCloseKey || (btn.__doomfilterCloseKey = String(Math.random()))]) {
                  return;
                }
                clickedClose[btn.__doomfilterCloseKey] = true;
                try { btn.click(); } catch (closeError) { /* ignore */ }
              });
            });
            await new Promise(function (resolve) { setTimeout(resolve, 120); });
          }
          if (hideStyle) {
            try { hideStyle.remove(); } catch (styleRemoveError) { /* ignore */ }
          }
          if (harvestClassAdded) {
            try { document.documentElement.classList.remove("doomfilter-transcript-harvest"); } catch (classError) { /* ignore */ }
          }
          try { window.scrollTo(0, savedY); } catch (scrollRestoreError) { /* ignore */ }
        }
      }

      try {
        var videoId = pageVideoId();
        if (!videoId) {
          return fail("no-video-id");
        }
        // Same-video rescan: reuse in-page segments harvested earlier in
        // this page session (SPA navigation to another video misses here).
        var pageCached = pageTranscriptCache();
        if (pageCached) {
          return {
            segments: pageCached.segments,
            source: pageCached.source || "transcript-panel",
            debugReason: "page-transcript-cache"
          };
        }
        var tracks = getTracks();

        // Tier 1a: player already fetched captions — sniffed body, ~5ms.
        try {
          var cachedBody = window.__doomfilterPotBodies && window.__doomfilterPotBodies[videoId];
          if (cachedBody && cachedBody.text) {
            var cachedSegments = parseTimedtextBody(cachedBody.text);
            if (cachedSegments.length >= 3) {
              rememberPageTranscript(cachedSegments);
              return { segments: cachedSegments, source: "pot-body", debugReason: "sniffed-body" };
            }
            failures.push("tier1-cached-body-empty");
          }
        } catch (bodyError) {
          failures.push("tier1-cached-body-error");
        }

        // Tier 1.5: native transcript panel / sniffed get_transcript body.
        // YouTube's own UI signs these first-party, so this tier is immune
        // to the timedtext refetch 429s and manual get_transcript 400s.
        try {
          var panelSegments = parseTranscriptPanelDom();
          if (panelSegments.length >= 3) {
            rememberPageTranscript(panelSegments);
            return { segments: panelSegments, source: "transcript-panel", debugReason: "panel-dom" };
          }
          var sniffedTranscript = window.__doomfilterTranscriptBodies && window.__doomfilterTranscriptBodies[videoId];
          if (sniffedTranscript && sniffedTranscript.text) {
            try {
              var sniffedSegments2 = [];
              collectTranscriptSegments(JSON.parse(sniffedTranscript.text), sniffedSegments2, 0);
              sniffedSegments2.sort(function (a, b) { return a.start - b.start; });
              if (sniffedSegments2.length >= 3) {
                rememberPageTranscript(sniffedSegments2);
                return { segments: sniffedSegments2, source: "get_transcript-sniffed", debugReason: "sniffed-get_transcript" };
              }
            } catch (sniffParseError) {
              failures.push("panel-sniff-parse");
            }
          }
          var harvestedSegments = await harvestTranscriptPanel(videoId);
          if (harvestedSegments.length >= 3) {
            rememberPageTranscript(harvestedSegments);
            return { segments: harvestedSegments, source: "transcript-panel", debugReason: "panel-harvest" };
          }
          failures.push(lastPanelHarvestFailure || "panel-empty");
        } catch (panelError) {
          failures.push("panel-error");
        }

        // Tier 1b: captured &pot=-signed timedtext URL (auto-mint CC if off).
        var candidates = collectPotCandidates(videoId);
        if (!candidates.length && !tracks.length) {
          // captionTracks often populate only AFTER the captions module
          // loads (chicken-and-egg: minting was skipped when tracks were
          // still empty at scan time). Load the module, then re-read.
          try {
            var earlyPlayer = document.getElementById("movie_player");
            if (earlyPlayer && typeof earlyPlayer.loadModule === "function") {
              var earlyLoad = earlyPlayer.loadModule("captions");
              if (earlyLoad && typeof earlyLoad.then === "function") {
                await earlyLoad;
              }
            }
          } catch (earlyLoadError) { /* fall through with whatever tracks exist */ }
          tracks = getTracks();
          candidates = collectPotCandidates(videoId);
        }
        if (!candidates.length && tracks.length) {
          var ccButton = null;
          try {
            ccButton = document.querySelector(".ytp-subtitles-button");
          } catch (ccError) {
            ccButton = null;
          }
          var ccWasOn = Boolean(ccButton && ccButton.getAttribute("aria-pressed") === "true");
          if (ccButton) {
            var mintDeadline = Date.now() + 1200;
            try {
              document.documentElement.classList.add("doomfilter-cc-minting");
              var playerEl = document.getElementById("movie_player");
              if (playerEl && typeof playerEl.loadModule === "function") {
                try {
                  var loadResult = playerEl.loadModule("captions");
                  if (loadResult && typeof loadResult.then === "function") {
                    await loadResult;
                  }
                } catch (loadError) { /* fall through to click */ }
              }
              try {
                if (ccWasOn) {
                  // CC already on but no usable capture: toggle off -> on so
                  // the player refetches timedtext fresh (sniffer captures
                  // the new arraybuffer/json body; zero manual refetch).
                  ccButton.click();
                  await new Promise(function (resolve) { setTimeout(resolve, 250); });
                  var ccOffButton = document.querySelector(".ytp-subtitles-button");
                  if (ccOffButton && ccOffButton.getAttribute("aria-pressed") !== "true") {
                    ccOffButton.click();
                  }
                } else {
                  ccButton.click();
                }
              } catch (clickError) { /* ignore */ }
              await new Promise(function (resolve) { setTimeout(resolve, 250); });
              try {
                var ccAfterFirst = document.querySelector(".ytp-subtitles-button");
                if (ccAfterFirst && ccAfterFirst.getAttribute("aria-pressed") !== "true") {
                  ccAfterFirst.click();
                }
              } catch (retryError) { /* ignore */ }
              while (Date.now() < mintDeadline) {
                var mintedBody = window.__doomfilterPotBodies && window.__doomfilterPotBodies[videoId];
                if (mintedBody && mintedBody.text) {
                  var mintedSegments = parseTimedtextBody(mintedBody.text);
                  if (mintedSegments.length >= 3) {
                    return { segments: mintedSegments, source: "pot-body", debugReason: "minted-body" };
                  }
                }
                candidates = collectPotCandidates(videoId);
                if (candidates.length) {
                  break;
                }
                await new Promise(function (resolve) { setTimeout(resolve, 80); });
              }
            } catch (mintError) {
              failures.push("tier1-mint-error");
            } finally {
              try {
                var ccNow = document.querySelector(".ytp-subtitles-button");
                if (ccNow) {
                  var ccPressedNow = ccNow.getAttribute("aria-pressed") === "true";
                  if (ccPressedNow !== ccWasOn) {
                    ccNow.click();
                  }
                }
              } catch (restoreError) { /* ignore */ }
              try {
                document.documentElement.classList.remove("doomfilter-cc-minting");
              } catch (classError) { /* ignore */ }
            }
          }
        }
        if (candidates.length) {
          var attempted = [];
          for (var c = 0; c < candidates.length && attempted.length < 3; c += 1) {
            attempted.push(candidates[c]);
          }
          // Preferred-track variant reusing the first captured pot(+c).
          var preferredTrack = pickPreferredTrack(tracks);
          if (preferredTrack && preferredTrack.baseUrl) {
            try {
              var potMatch = /[?&]pot=([^&]+)/.exec(attempted[0] || "");
              var cMatch = /[?&]c=([^&]+)/.exec(attempted[0] || "");
              if (potMatch && String(preferredTrack.baseUrl).indexOf("pot=") === -1) {
                var variant = preferredTrack.baseUrl +
                  (preferredTrack.baseUrl.indexOf("?") === -1 ? "?" : "&") +
                  "pot=" + potMatch[1] + (cMatch ? "&c=" + cMatch[1] : "");
                if (variant.indexOf("fmt=") === -1) {
                  variant += "&fmt=json3";
                }
                attempted.push(variant);
              }
            } catch (variantError) { /* ignore */ }
          }
          for (var a = 0; a < attempted.length; a += 1) {
            try {
              var fetchUrl = attempted[a];
              if (fetchUrl.indexOf("fmt=") === -1 && fetchUrl.indexOf("/api/timedtext") !== -1) {
                fetchUrl += (fetchUrl.indexOf("?") === -1 ? "?" : "&") + "fmt=json3";
              }
              var response = await fetch(fetchUrl, { credentials: "include" });
              if (!response.ok) {
                failures.push("tier1-http-" + response.status);
                continue;
              }
              var body = await response.text();
              if (!body || body.trim().length < 2) {
                failures.push("tier1-empty-body");
                continue;
              }
              var segments = parseTimedtextBody(body);
              if (segments.length >= 3) {
                rememberPageTranscript(segments);
                return { segments: segments, source: "pot-timedtext", debugReason: "pot-url" };
              }
              failures.push("tier1-no-segments");
            } catch (fetchError) {
              failures.push("tier1-fetch-error");
            }
          }
        } else {
          // Last resort within Tier 1: any timedtext URL the player fetched
          // for this video (some surfaces serve unsigned tracks that work).
          var unsignedCandidates = collectPotCandidates(videoId, false);
          if (unsignedCandidates.length) {
            failures.push("tier1-unsigned-urls");
            candidates = unsignedCandidates;
          } else {
            failures.push("tier1-no-pot-url");
          }
        }
        if (candidates.length && failures.indexOf("tier1-unsigned-urls") !== -1) {
          // fall through to the fetch loop below via the candidates path
          try {
            var unsignedResponse = await fetch(candidates[0] + (candidates[0].indexOf("fmt=") === -1 ? "&fmt=json3" : ""), { credentials: "include" });
            if (unsignedResponse.ok) {
              var unsignedBody = await unsignedResponse.text();
              var unsignedSegments = parseTimedtextBody(unsignedBody);
              if (unsignedSegments.length >= 3) {
                return { segments: unsignedSegments, source: "pot-timedtext", debugReason: "unsigned-url" };
              }
            }
            failures.push("tier1-unsigned-empty");
          } catch (unsignedError) {
            failures.push("tier1-unsigned-error");
          }
          candidates = [];
        }

        // Tier 2: get_transcript with SPA-staleness-guarded params source.
        try {
          var params = null;
          var initialData = window.ytInitialData;
          if (initialData && dataVideoId(initialData) === videoId) {
            params = findTranscriptParams(initialData, 0, []);
          }
          if (!params) {
            var flexy = null;
            try {
              var flexyEl = document.querySelector("ytd-watch-flexy");
              flexy = flexyEl && flexyEl.data;
            } catch (flexyError) {
              flexy = null;
            }
            if (flexy && typeof flexy === "object") {
              var flexyVideoId = dataVideoId(flexy);
              if (!flexyVideoId || flexyVideoId === videoId) {
                params = findTranscriptParams(flexy, 0, []);
              }
            }
          }
          if (!params) {
            failures.push("tier2-stale-ytInitialData");
          } else {
            var apiKey = window.ytcfg && typeof window.ytcfg.get === "function" ? window.ytcfg.get("INNERTUBE_API_KEY") : "";
            var context = window.ytcfg && typeof window.ytcfg.get === "function" ? window.ytcfg.get("INNERTUBE_CONTEXT") : null;
            if (!context || typeof context !== "object") {
              context = {
                client: {
                  clientName: (window.ytcfg && window.ytcfg.get && window.ytcfg.get("INNERTUBE_CLIENT_NAME")) || "WEB",
                  clientVersion: (window.ytcfg && window.ytcfg.get && window.ytcfg.get("INNERTUBE_CLIENT_VERSION")) || "2.20240101.00.00",
                  hl: "en",
                  gl: "US"
                }
              };
            }
            if (!apiKey) {
              failures.push("tier2-no-api-key");
            } else {
              var transcriptResponse = await fetch(
                "https://www.youtube.com/youtubei/v1/get_transcript?key=" + encodeURIComponent(apiKey),
                {
                  method: "POST",
                  credentials: "include",
                  headers: {
                    "Content-Type": "application/json",
                    "X-Goog-Visitor-Id": (window.ytcfg && window.ytcfg.get && window.ytcfg.get("VISITOR_DATA")) || "",
                    "X-YouTube-Client-Name": "1",
                    "X-YouTube-Client-Version": (window.ytcfg && window.ytcfg.get && window.ytcfg.get("INNERTUBE_CLIENT_VERSION")) || "2.20240101.00.00"
                  },
                  body: JSON.stringify({ context: context, params: params })
                }
              );
              if (!transcriptResponse.ok) {
                failures.push("tier2-http-" + transcriptResponse.status);
              } else {
                var transcriptData = await transcriptResponse.json();
                var transcriptSegments = [];
                collectTranscriptSegments(transcriptData, transcriptSegments, 0);
                transcriptSegments.sort(function (x, y) { return x.start - y.start; });
                if (transcriptSegments.length >= 3) {
                  rememberPageTranscript(transcriptSegments);
                  return { segments: transcriptSegments, source: "get_transcript", debugReason: "tier2-params" };
                }
                failures.push("tier2-no-segments");
              }
            }
          }
        } catch (tier2Error) {
          failures.push("tier2-error");
        }

        return fail(failures.join(";") || "tier1+tier2-failed");
      } catch (error) {
        return fail("exception:" + String((error && error.message) || error).slice(0, 120));
      }
    })();
  }

  function debugLabelForHint(hint) {
    if (!hint) {
      return "no browser hint";
    }
    var segs = Array.isArray(hint.segments) ? hint.segments.length : 0;
    var ms = Number(hint.elapsedMs) || 0;
    if (segs >= 3) {
      return hint.source + ": " + segs + " segs in " + ms + "ms";
    }
    return "failed (" + (hint.debugReason || hint.source || "unknown") + ") after " + ms + "ms";
  }

  async function fetchYouTubeTimedtextTranscript(tabId) {
    var startedAt = Date.now();
    var empty = { segments: [], source: "failed", debugReason: "unavailable", elapsedMs: 0 };
    if (!ext.scripting || typeof ext.scripting.executeScript !== "function" || !ext.tabs) {
      empty.elapsedMs = Date.now() - startedAt;
      return empty;
    }
    try {
      var injection = ext.scripting.executeScript({
        target: { tabId: tabId },
        world: "MAIN",
        func: extractYouTubeTimedtextInPage
      });
      var timedOut = new Promise(function (resolve) {
        setTimeout(function () {
          resolve(null);
        }, 8000);
      });
      var result = await Promise.race([injection, timedOut]);
      var elapsedMs = Date.now() - startedAt;
      if (!result) {
        return { segments: [], source: "failed", debugReason: "tier1+2-timeout-8s", elapsedMs: elapsedMs };
      }
      var payload = result && result[0] ? result[0].result : null;
      if (!payload) {
        return { segments: [], source: "failed", debugReason: "tier1+2-no-result", elapsedMs: elapsedMs };
      }
      var segments = sanitizeExtensionSegments(payload.segments);
      return {
        segments: segments,
        source: payload.source || "failed",
        debugReason: payload.debugReason || (payload.error ? String(payload.error) : ""),
        elapsedMs: elapsedMs
      };
    } catch (error) {
      return {
        segments: [],
        source: "failed",
        debugReason: "inject-error:" + String((error && error.message) || error).slice(0, 120),
        elapsedMs: Date.now() - startedAt
      };
    }
  }

  async function fetchLiveCaptionTranscript(tabId) {
    var startedAt = Date.now();
    var empty = { segments: [], source: "failed", debugReason: "live-captions-unavailable", elapsedMs: 0 };
    if (!ext.tabs || typeof ext.tabs.sendMessage !== "function") {
      empty.elapsedMs = Date.now() - startedAt;
      return empty;
    }
    try {
      var response = await ext.tabs.sendMessage(tabId, { type: "DOOMFILTER_GET_LIVE_CAPTIONS" });
      var segments = sanitizeExtensionSegments(response && response.segments);
      if (segments.length < 3) {
        // Live-caption accumulation starts when first polled; when CC is
        // visibly on, give the DOM captions up to ~3.5s to accumulate
        // instead of failing on the first instant snapshot.
        var ccOn = false;
        try {
          var pong = await ext.tabs.sendMessage(tabId, { type: "DOOMFILTER_PING" });
          ccOn = Boolean(pong && pong.ccOn);
        } catch (pingError) { ccOn = false; }
        if (ccOn) {
          var captionDeadline = Date.now() + 3500;
          while (segments.length < 3 && Date.now() < captionDeadline) {
            await new Promise(function (resolve) { setTimeout(resolve, 500); });
            try {
              response = await ext.tabs.sendMessage(tabId, { type: "DOOMFILTER_GET_LIVE_CAPTIONS" });
            } catch (retryError) {
              break;
            }
            var retrySegments = sanitizeExtensionSegments(response && response.segments);
            if (retrySegments.length > segments.length) {
              segments = retrySegments;
            }
          }
        }
      }
      var trackSource = response && response.transcript_source === "browser_text_tracks";
      return {
        segments: segments,
        source: segments.length >= 3 ? (trackSource ? "browser_text_tracks" : "live-captions") : "failed",
        debugReason: segments.length >= 3 ? (trackSource ? "text-tracks" : "live-dom") : "live-captions-" + segments.length + "-segs",
        elapsedMs: Date.now() - startedAt
      };
    } catch (error) {
      return {
        segments: [],
        source: "failed",
        debugReason: "live-captions-error",
        elapsedMs: Date.now() - startedAt
      };
    }
  }

  async function tabVideoIdOrNull(tabId) {
    try {
      if (!ext.tabs || typeof ext.tabs.get !== "function") {
        return null;
      }
      var tabNow = await ext.tabs.get(tabId);
      return tabNow && tabNow.url ? extractYouTubeId(new URL(tabNow.url)) : null;
    } catch (tabError) {
      return null;
    }
  }

  function rememberTabPageTranscript(videoId, hint) {
    try {
      if (videoId && hint && hint.segments && hint.segments.length >= 3) {
        window.__doomfilterPageTranscript = {
          videoId: videoId,
          segments: hint.segments,
          source: hint.source || "transcript-panel"
        };
      }
    } catch (rememberError) { /* ephemeral cache is best-effort only */ }
  }

  async function collectExtensionTranscript(tabId, platform) {
    var startedAt = Date.now();
    var best = null;
    var cacheVideoId = null;
    if (platform === "youtube") {
      // Same-video rescan fast path: segments harvested earlier for this
      // exact video are held on window.__doomfilterPageTranscript, so no
      // YouTube DOM re-open is needed. An entry for a DIFFERENT video
      // (SPA navigation) is dropped instead of reused.
      cacheVideoId = await tabVideoIdOrNull(tabId);
      try {
        var cachedPage = window.__doomfilterPageTranscript;
        if (cachedPage && cacheVideoId && cachedPage.videoId !== cacheVideoId) {
          try { delete window.__doomfilterPageTranscript; } catch (clearError) { /* ignore */ }
          cachedPage = null;
        }
        if (
          cachedPage &&
          cacheVideoId &&
          cachedPage.videoId === cacheVideoId &&
          Array.isArray(cachedPage.segments) &&
          cachedPage.segments.length >= 3
        ) {
          var pageHit = {
            segments: sanitizeExtensionSegments(cachedPage.segments),
            source: cachedPage.source || "transcript-panel",
            debugReason: "page-transcript-cache",
            elapsedMs: Date.now() - startedAt
          };
          if (pageHit.segments.length >= 3) {
            console.log("[DoomFilter] transcript hint: " + debugLabelForHint(pageHit));
            return pageHit;
          }
        }
      } catch (cacheError) { /* fall through to live harvest tiers */ }
      var tier12 = await fetchYouTubeTimedtextTranscript(tabId);
      tier12.elapsedMs = Date.now() - startedAt;
      best = tier12;
      if (tier12.segments && tier12.segments.length >= 3) {
        rememberTabPageTranscript(cacheVideoId, tier12);
        console.log("[DoomFilter] transcript hint: " + debugLabelForHint(tier12));
        try {
          var tabNow = await ext.tabs.get(tabId);
          var vid = tabNow && tabNow.url ? extractYouTubeId(new URL(tabNow.url)) : null;
          if (vid) {
            var pending = ext.tabs.sendMessage(tabId, { type: "DOOMFILTER_POT_READY", videoId: vid });
            if (pending && typeof pending.catch === "function") {
              pending.catch(function () {});
            }
          }
        } catch (potReadyError) { /* ambient */ }
        return tier12;
      }
    }
    var live = await fetchLiveCaptionTranscript(tabId);
    live.elapsedMs = Date.now() - startedAt;
    if (live.segments && live.segments.length >= 3) {
      rememberTabPageTranscript(cacheVideoId, live);
      console.log("[DoomFilter] transcript hint: " + debugLabelForHint(live));
      return live;
    }
    var fallback = best && best.segments && live.segments && live.segments.length > best.segments.length ? live : (best || live);
    console.log("[DoomFilter] transcript hint: " + debugLabelForHint(fallback));
    return fallback;
  }

  // -------------------------------------------------------------------------
  // Actions: Scan (fact-check / web search) + Detect Deepfake (independent)
  // -------------------------------------------------------------------------

  async function fetchBackgroundScanState(tabId) {
    try {
      var resp = await ext.runtime.sendMessage({ type: "DOOMFILTER_GET_SCAN_STATE", tabId: tabId });
      return resp && resp.ok && resp.state ? resp.state : null;
    } catch (error) {
      return null;
    }
  }

  function isLiveBackgroundScan(scanState) {
    if (!scanState || scanState.status !== "running") {
      return false;
    }
    // Orphan guard: a scan whose worker died mid-stream stops persisting
    // updates; don't attach to a fossil state forever.
    var updatedAt = Number(scanState.updatedAt || 0);
    return !updatedAt || Date.now() - updatedAt < 120000;
  }

  // Reattach this popup to an already-running background scan (e.g. popup was
  // closed and reopened mid-scan) instead of starting a duplicate that aborts
  // the original and surfaces a stale "Scan cancelled." error.
  function attachToBackgroundScan(tab, existingState) {
    var seq = ++state.actionSeq;
    clearStatusTimers();
    // Hydrate the scanning elapsed timer from the persisted scan start so
    // reopening mid-scan shows true elapsed time, not 0:00.
    var persistedStart = Number(existingState && existingState.startedAt || 0);
    var scanStartedAt = persistedStart && persistedStart <= Date.now() ? persistedStart : Date.now();
    state.scanStartedAt = scanStartedAt;
    setBusy(true, "scan");
    if (existingState) {
      applyScanState(existingState, seq);
    }
    state.elapsedTimer = setInterval(function () {
      if (seq !== state.actionSeq || !state.busy) {
        return;
      }
      var elapsedSec = Math.floor((Date.now() - scanStartedAt) / 1000);
      var suffix = " (" + formatTime(elapsedSec) + ")";
      if (state.streamStatusText) {
        setStatus("loading", state.streamStatusText, "Live scan in progress" + suffix + " \u2014 closing this popup won\u2019t stop it.");
      } else {
        setStatus("loading", "Scanning in background...", "Verifying claims against live sources." + suffix);
      }
    }, 500);
    pollScanState(seq, tab.id);
    return seq;
  }

  function applyScanState(scanState, seq) {
    if (!scanState || seq !== state.actionSeq) {
      return;
    }
    renderPipelineSteps(scanState.steps);
    if (scanState.status === "running") {
      if (scanState.part) {
        state.streamStatusText = "Part " + scanState.part + "/" + (scanState.totalParts || "?") +
          " armed (" + (scanState.armed || 0) + " checkpoints) \u2014 scanning rest in background\u2026";
      } else {
        state.streamStatusText = "Scanning in background\u2026";
      }
      if (scanState.part) {
        setScanProgress(scanState.part, scanState.totalParts, scanState.armed);
      }
      return;
    }
    // Stale cancellation from a scan superseded by a newer one: keep polling
    // and let the live scan's state land instead of surfacing a dead error.
    if (
      scanState.status === "superseded" ||
      (scanState.status === "error" && scanState.detail === "Scan cancelled.")
    ) {
      return;
    }
    stopScanPoll();
    clearStatusTimers();
    if (scanState.status === "complete") {
      // Fact-check pipeline only: never mix in deepfake state here.
      // Render BEFORE setBusy(false): lastTimeline must exist when the
      // phase is computed, or a reopened popup drops back to idle and the
      // result (with its Redo pill) never shows.
      renderVerdictReport({
        triggers: Array.isArray(scanState.triggers) ? scanState.triggers : [],
        deepfake_analysis: null
      }, { updatedAt: scanState.updatedAt });
      setBusy(false, null);
      setPopupPhase("result");
      placeActionButtons("result");
      maybeFireLightning();
      var count = Number(scanState.totalTriggers || scanState.armed || 0);
      setStatus(
        "success",
        "Armed: " + count + " checkpoints ready",
        "Close this popup and keep watching." +
          (scanState.firstTriggerSec !== null && typeof scanState.firstTriggerSec !== "undefined"
            ? " First checkpoint at " + formatTime(scanState.firstTriggerSec) + "."
            : "")
      );
    } else {
      setBusy(false, null);
      setStatus("error", "Scan failed", scanState.detail || "Background scan failed.");
      showScanError(scanState.detail || "Background scan failed.");
    }
  }

  function pollScanState(seq, tabId) {
    stopScanPoll();
    var tick = function () {
      if (seq !== state.actionSeq) {
        stopScanPoll();
        return;
      }
      try {
        var pending = ext.runtime.sendMessage({ type: "DOOMFILTER_GET_SCAN_STATE", tabId: tabId });
        if (pending && typeof pending.then === "function") {
          pending.then(function (response) {
            if (response && response.state) {
              applyScanState(response.state, seq);
            }
          }).catch(function () {});
        }
      } catch (error) {
        /* background unavailable mid-poll; direct fallback already decided */
      }
    };
    tick();
    state.scanPollTimer = setInterval(tick, 700);
  }

  function notifyTabScanSignal(tabId, type) {
    try {
      if (tabId && ext.tabs && typeof ext.tabs.sendMessage === "function") {
        var pending = ext.tabs.sendMessage(tabId, { type: type });
        if (pending && typeof pending.catch === "function") pending.catch(function () {});
      }
    } catch (error) { /* content script may not be injected yet; progress will mount the pill */ }
  }

  function notifyScanStarted(tab) {
    try {
      if (!tab || !tab.id || !ext.tabs || typeof ext.tabs.sendMessage !== "function") return;
      var videoId = null;
      try { videoId = extractYouTubeId(new URL(tab.url)); } catch (error) { videoId = null; }
      var pending = ext.tabs.sendMessage(tab.id, {
        type: "DOOMFILTER_SCAN_STARTED",
        url: tab.url || "",
        videoId: videoId
      });
      if (pending && typeof pending.catch === "function") pending.catch(function () {});
    } catch (error) { /* ambient: background progress mounts the pill regardless */ }
  }

  function notifyScanEnded(tabId) {
    notifyTabScanSignal(tabId, "DOOMFILTER_SCAN_ENDED");
  }

  function showScanError(message) {
    if (els.scanErrorBanner) {
      els.scanErrorBanner.textContent = String(message || "Scan failed.");
      els.scanErrorBanner.hidden = false;
    }
  }

  function clearScanError() {
    if (els.scanErrorBanner) {
      els.scanErrorBanner.textContent = "";
      els.scanErrorBanner.hidden = true;
    }
  }

  function revertScanLaunch(message) {
    state.scanLaunchInFlight = false;
    notifyScanEnded(state.activeTab && state.activeTab.id);
    setBusy(false, null);
    showScanError(message);
    renderPipelineSteps([{
      step_id: "scan",
      status: "error",
      message: String(message || "Scan could not start."),
      elapsed_sec: 0
    }]);
    setStatus("error", "Scanning stopped", String(message || "Scan could not start."));
  }

  function cancelActiveScan() {
    state.scanLaunchInFlight = false;
    notifyScanEnded(state.activeTab && state.activeTab.id);
    state.actionSeq += 1;
    clearStatusTimers();
    stopScanPoll();
    if (state.abortController) {
      try {
        state.abortController.abort();
      } catch (error) { /* ignore */ }
      state.abortController = null;
    }
    try {
      var pending = ext.runtime.sendMessage({
        type: "DOOMFILTER_CANCEL_SCAN",
        tabId: state.activeTab && state.activeTab.id
      });
      if (pending && typeof pending.catch === "function") {
        pending.catch(function () {});
      }
      var pendingDeepfake = ext.runtime.sendMessage({
        type: "DOOMFILTER_CANCEL_DEEPFAKE",
        tabId: state.activeTab && state.activeTab.id
      });
      if (pendingDeepfake && typeof pendingDeepfake.catch === "function") {
        pendingDeepfake.catch(function () {});
      }
    } catch (error) { /* background may be asleep; local cancel still applies */ }
    stopDeepfakePoll();
    state.streamStatusText = "";
    setBusy(false, null);
    setStatus("idle", "Scan cancelled.", "The scan was stopped. Click Scan This Video to try again.");
  }

  async function handleScanClick() {
    if (state.busy) {
      // Click-while-scanning is the Cancel affordance: the reparented
      // #scanBtn reads "Cancel Scan" for both scan and deepfake runs, and
      // cancelActiveScan stops either transport. This also covers a cancel
      // during the pre-flight launch below (busy is set synchronously).
      cancelActiveScan();
      return;
    }
    if (state.scanLaunchInFlight) {
      return;
    }
    // Instant launch (0ms): flip to scanning synchronously BEFORE any
    // await so the hero expands and the bloom/timer start within one
    // frame. Transcript harvest + transport selection run behind it.
    var launchSeq = ++state.actionSeq;
    state.scanLaunchInFlight = true;
    clearScanError();
    setHeroTone("emerald");
    setPopupPhase("scanning");
    setBusy(true, "scan");
    setStatus("loading", "Scanning video...", "Collecting transcript and starting the scan...");
    function launchAborted() {
      return launchSeq !== state.actionSeq || !state.scanLaunchInFlight;
    }
    var tab = state.activeTab;
    var info = state.tabInfo;
    if (!tab || typeof tab.url !== "string") {
      revertScanLaunch("Open a video first");
      return;
    }
    // Non-blocking: mount the on-video scan badge immediately, in parallel
    // with the transcript harvest below.
    notifyScanStarted(tab);
    if (!info.scanSupported) {
      revertScanLaunch(info.detail || "This tab can't be scanned.");
      return;
    }
    var extensionTranscript;
    try {
      await ensureContentScript(tab.id);
      if (launchAborted()) return;
      // Collect the rescue transcript once, before choosing a transport, so
      // the background worker and the popup-stream fallback send the same hint.
      try {
        extensionTranscript = await collectExtensionTranscript(tab.id, info.platform);
      } catch (hintError) {
        extensionTranscript = null;
      }
      if (launchAborted()) return;
      // Reuse a live background scan for this tab/URL instead of aborting it
      // with a duplicate START_SCAN (the classic "Scan cancelled." loop when
      // the popup is reopened mid-scan).
      var existingScan = await fetchBackgroundScanState(tab.id);
      if (launchAborted()) return;
      if (
        isLiveBackgroundScan(existingScan) &&
        existingScan.url === canonicalizeScanUrl(state.resolvedVideoUrl || tab.url)
      ) {
        console.log("[DoomFilter] scan transport: background (resuming)", existingScan.url);
        state.scanLaunchInFlight = false;
        attachToBackgroundScan(tab, existingScan);
        return;
      }
      var scanMessage = {
        type: "DOOMFILTER_START_SCAN",
        tabId: tab.id,
        url: canonicalizeScanUrl(state.resolvedVideoUrl || tab.url),
        video_title: cleanVideoTitle(tab) || undefined,
        apiKey: state.apiKeyValue
      };
      if (extensionTranscript && extensionTranscript.segments && extensionTranscript.segments.length >= 3) {
        scanMessage.transcript_segments = extensionTranscript.segments;
        scanMessage.transcript_source = extensionTranscript.source;
      }
      if (extensionTranscript) {
        scanMessage.transcript_hint_debug = debugLabelForHint(extensionTranscript);
      }
      var resp = await ext.runtime.sendMessage(scanMessage);
      if (launchAborted()) {
        // Cancelled while START_SCAN was in flight: the background may
        // already have started it, so explicitly cancel there too.
        try {
          var cancelPending = ext.runtime.sendMessage({
            type: "DOOMFILTER_CANCEL_SCAN",
            tabId: tab.id
          });
          if (cancelPending && typeof cancelPending.catch === "function") cancelPending.catch(function () {});
        } catch (error) { /* background may be asleep; local cancel already applied */ }
        return;
      }
      if (!resp || !resp.ok) {
        throw new Error("background unavailable");
      }
      state.scanLaunchInFlight = false;
      console.log("[DoomFilter] scan transport: background", scanMessage.url);
    } catch (bgErr) {
      if (launchAborted()) return;
      state.scanLaunchInFlight = false;
      return handleScanClickDirect(true, extensionTranscript);
    }
    var seq = ++state.actionSeq;
    clearStatusTimers();
    renderPipelineSteps([]);
    setBusy(true, "scan");
    setStatus("loading", "Fetching transcript...", "Starting background fact-check scan. (0:00)");
    var scanStartedAt = Date.now();
    state.elapsedTimer = setInterval(function () {
      if (seq !== state.actionSeq || !state.busy) {
        return;
      }
      var elapsedSec = Math.floor((Date.now() - scanStartedAt) / 1000);
      var suffix = " (" + formatTime(elapsedSec) + ")";
      if (state.streamStatusText) {
        setStatus("loading", state.streamStatusText, "Live scan in progress" + suffix + " \u2014 closing this popup won\u2019t stop it.");
      } else if (elapsedSec < 5) {
        setStatus("loading", "Fetching transcript...", "Pulling timestamped captions or transcribing the audio." + suffix);
      } else {
        setStatus("loading", "Cross-checking sources...", "Verifying claims against live sources." + suffix);
      }
    }, 500);
    pollScanState(seq, tab.id);
  }

  async function handleScanClickDirect(alreadyRunning, precollectedTranscript) {
    if (state.busy && !alreadyRunning) {
      return;
    }
    var tab = state.activeTab;
    var info = state.tabInfo;
    if (!tab || typeof tab.url !== "string" || !info.scanSupported) {
      setStatus("error", "Open a video first", info.detail || "This tab can't be scanned.");
      return;
    }

    var seq = ++state.actionSeq;
    var tabId = tab.id;
    var requestUrl = canonicalizeScanUrl(state.resolvedVideoUrl || tab.url);

    clearStatusTimers();
    renderPipelineSteps([]);
    setBusy(true, "scan");
    setStatus(
      "loading",
      "Fetching transcript...",
      "Pulling timestamped captions or transcribing the audio locally. (0:00)"
    );
    // Live elapsed counter + rotating phase hints so long scans never look hung.
    var scanStartedAt = Date.now();
    state.elapsedTimer = setInterval(function () {
      if (seq !== state.actionSeq || !state.busy) {
        return;
      }
      var elapsedSec = Math.floor((Date.now() - scanStartedAt) / 1000);
      var suffix = " (" + formatTime(elapsedSec) + ")";
      if (state.streamStatusText) {
        setStatus("loading", state.streamStatusText, "Live scan in progress" + suffix + " \u2014 keep this popup open until the scan finishes (the packaged Chrome build can scan in the background).");
        return;
      }
      if (elapsedSec < 5) {
        setStatus("loading", "Fetching transcript...", "Pulling timestamped captions or transcribing the audio locally." + suffix);
      } else if (elapsedSec < 20) {
        setStatus("loading", "Extracting claims...", "Reading the transcript for checkable claims." + suffix);
      } else {
        setStatus("loading", "Cross-checking sources...", "Verifying claims against live sources; long videos can take a minute." + suffix);
      }
    }, 500);

    try {
      // Best-effort rescue transcript from the page itself. Backend captions
      // remain primary; trusted timedtext is only a fallback before Whisper.
      // Reuse the hint collected before transport selection when provided.
      var extensionTranscript =
        typeof precollectedTranscript !== "undefined" ? precollectedTranscript : null;
      if (typeof precollectedTranscript === "undefined") {
        try {
          extensionTranscript = await collectExtensionTranscript(tabId, info.platform);
        } catch (hintError) {
          extensionTranscript = null;
        }
      }
      if (seq !== state.actionSeq) {
        return;
      }
      var analyzeBody = { url: requestUrl, video_title: cleanVideoTitle(tab) || undefined };
      if (extensionTranscript && extensionTranscript.segments && extensionTranscript.segments.length >= 3) {
        analyzeBody.transcript_segments = extensionTranscript.segments;
        analyzeBody.transcript_source = extensionTranscript.source;
      }
      if (extensionTranscript) {
        analyzeBody.transcript_hint_debug = debugLabelForHint(extensionTranscript);
      }

      // Popup-stream transport: this popup owns POST /analyze/stream directly
      // (used when no background worker is registered, e.g. unpacked Chrome
      // from source). It NEVER falls back to the blocking sync POST /analyze.
      // Closing the popup ends this fetch; the packaged Chrome build (with a
      // service worker) streams via background.js instead.
      console.log("[DoomFilter] scan transport: popup-stream", requestUrl);
      state.streamStatusText = "Streaming scan from popup \u2014 keep this popup open\u2026";
      setStatus(
        "loading",
        "Streaming scan...",
        "Streaming checkpoints in live from the backend \u2014 keep this popup open until it finishes. (0:00)"
      );
      var streamController = new AbortController();
      state.abortController = streamController;
      var streamTimedOut = false;
      var streamTimer = setTimeout(function () {
        streamTimedOut = true;
        try {
          streamController.abort();
        } catch (error) {
          /* ignore */
        }
      }, ANALYZE_TIMEOUT_MS);
      var streamedCount = 0;
      var streamedSteps = [];
      var streamedTriggers = [];
      var streamedFirstSec = null;
      var streamedDoneTotal = null;
      var sawStreamDone = false;
      function noteStreamedTrigger(trigger) {
        streamedCount += 1;
        streamedTriggers.push(trigger);
        var sec = Number(trigger && trigger.trigger_sec);
        if (Number.isFinite(sec) && (streamedFirstSec === null || sec < streamedFirstSec)) {
          streamedFirstSec = sec;
        }
      }
      function appendStreamedTriggers(triggers) {
        triggers.forEach(noteStreamedTrigger);
        try {
          var pending = ext.tabs.sendMessage(tabId, {
            type: "DOOMFILTER_APPEND_TRIGGERS",
            triggers: triggers,
            videoId: (function () { try { return extractYouTubeId(new URL(requestUrl)); } catch (e) { return null; } })()
          });
          if (pending && typeof pending.catch === "function") {
            pending.catch(function () {});
          }
        } catch (error) {
          /* content script may attach later; appends also counted locally */
        }
      }
      function streamAbortError() {
        if (streamTimedOut) {
          return new RequestError("The backend took too long to respond. Try a shorter video or check the server.", "timeout");
        }
        return new RequestError("Cancelled.", "aborted");
      }
      try {
        var streamHeaders = { "Content-Type": "application/json" };
        if (state.apiKeyValue) {
          streamHeaders["X-API-Key"] = state.apiKeyValue;
        }
        var streamResponse;
        try {
          streamResponse = await fetch(BACKEND_URL + "/analyze/stream", {
            method: "POST",
            headers: streamHeaders,
            body: JSON.stringify(analyzeBody),
            signal: streamController.signal,
            cache: "no-store"
          });
        } catch (fetchError) {
          if (fetchError && fetchError.name === "AbortError") {
            throw streamAbortError();
          }
          throw new RequestError("Can't reach the DoomFilter backend. Start it with: cd backend && python main.py", "offline");
        }
        if (!streamResponse.ok || !streamResponse.body || typeof streamResponse.body.getReader !== "function") {
          var streamDetail = "Backend returned HTTP " + streamResponse.status + ".";
          try {
            var errBody = await streamResponse.json();
            if (errBody && errBody.detail) {
              streamDetail = String(errBody.detail);
            }
          } catch (error) {
            /* non-JSON error body; keep the HTTP status detail */
          }
          throw new RequestError(streamDetail, "bad_response");
        }
        var streamReader = streamResponse.body.getReader();
        var streamDecoder = new TextDecoder();
        var streamBuffer = "";
        for (;;) {
          var streamChunk;
          try {
            streamChunk = await streamReader.read();
          } catch (readError) {
            if (readError && readError.name === "AbortError") {
              throw streamAbortError();
            }
            throw new RequestError("The backend response was interrupted.", "bad_response");
          }
          if (streamChunk.done) {
            break;
          }
          if (seq !== state.actionSeq) {
            try {
              streamController.abort();
            } catch (error) {
              /* ignore */
            }
            throw new RequestError("Cancelled.", "aborted");
          }
          streamBuffer += streamDecoder.decode(streamChunk.value, { stream: true });
          var newlineAt;
          while ((newlineAt = streamBuffer.indexOf("\n")) >= 0) {
            var streamLine = streamBuffer.slice(0, newlineAt).trim();
            streamBuffer = streamBuffer.slice(newlineAt + 1);
            if (!streamLine) {
              continue;
            }
            var streamEvent;
            try {
              streamEvent = JSON.parse(streamLine);
            } catch (error) {
              continue;
            }
            if (streamEvent.type === "step") {
              var stepId = String(streamEvent.step_id || "");
              var existingStepIdx = -1;
              for (var stepIdx = 0; stepIdx < streamedSteps.length; stepIdx += 1) {
                if (String(streamedSteps[stepIdx].step_id || "") === stepId && stepId) {
                  existingStepIdx = stepIdx;
                  break;
                }
              }
              if (existingStepIdx >= 0) {
                streamedSteps[existingStepIdx] = streamEvent;
              } else {
                streamedSteps.push(streamEvent);
                if (streamedSteps.length > 25) {
                  streamedSteps.shift();
                }
              }
              renderPipelineSteps(streamedSteps);
            } else if (streamEvent.type === "meta") {
              state.streamStatusText =
                "Streaming scan: " + (streamEvent.total_parts || "?") +
                " parts \u2014 checkpoints appear live (keep popup open)\u2026";
            } else if (streamEvent.type === "part_ready") {
              var partTriggers = Array.isArray(streamEvent.triggers) ? streamEvent.triggers : [];
              appendStreamedTriggers(partTriggers);
              setScanProgress(streamEvent.part, streamEvent.total_parts, streamedCount);
              state.streamStatusText =
                "Part " + streamEvent.part + "/" + (streamEvent.total_parts || "?") +
                " armed (" + streamedCount + " checkpoints) \u2014 keep this popup open\u2026";
            } else if (streamEvent.type === "forensics_ready") {
              // Fact-check mode ignores the SKIPPED placeholder; only a real
              // completed forensics result would be shown (legacy compatibility).
              var streamAnalysis = streamEvent.deepfake_analysis;
              var streamDfStatus = String(streamAnalysis && streamAnalysis.status || "").toUpperCase();
              if (streamAnalysis && streamDfStatus === "COMPLETED") {
                renderForensics(streamAnalysis);
              }
              if (streamEvent.deepfake_trigger) {
                appendStreamedTriggers([streamEvent.deepfake_trigger]);
              }
            } else if (streamEvent.type === "done") {
              streamedDoneTotal = Number(streamEvent.total_triggers);
              sawStreamDone = true;
            } else if (streamEvent.type === "error") {
              throw new RequestError(String(streamEvent.detail || "Scan failed."), "stream_error");
            }
          }
        }
      } finally {
        clearTimeout(streamTimer);
        if (state.abortController === streamController) {
          state.abortController = null;
        }
      }
      if (seq !== state.actionSeq) {
        return;
      }
      if (!sawStreamDone) {
        throw new RequestError("Stream ended unexpectedly. Try scanning again.", "bad_response");
      }
      var streamedFinalCount =
        streamedDoneTotal !== null && Number.isFinite(Number(streamedDoneTotal))
          ? Number(streamedDoneTotal)
          : streamedCount;
      clearStatusTimers();
      // Fact-check pipeline only: never mix in standalone deepfake state.
      renderVerdictReport({
        triggers: streamedTriggers,
        deepfake_analysis: null
      });
      maybeFireLightning();
      if (streamedFinalCount <= 0) {
        setStatus(
          "success",
          "Armed: 0 checkpoints ready",
          "No checkable factual claims were found in this video, so playback will not be interrupted."
        );
      } else {
        setStatus(
          "success",
          "Armed: " + streamedFinalCount + " checkpoints ready",
          "Streamed live from this popup \u2014 close it and keep watching." +
            (streamedFirstSec !== null ? " First checkpoint at " + formatTime(streamedFirstSec) + "." : "")
        );
      }
    } catch (error) {
      if (seq !== state.actionSeq || (error && error.code === "aborted")) {
        return;
      }
      clearStatusTimers();
      setStatus("error", "Scan failed", friendlyError(error));
      showScanError(friendlyError(error));
    } finally {
      clearStatusTimers();
      if (seq === state.actionSeq) {
        setBusy(false, null);
      }
    }
  }

  function cropScreenshotToJpegBase64(dataUrl, rect, dpr) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () {
        try {
          var sx = Math.max(0, Math.round((Number(rect.left) || 0) * dpr));
          var sy = Math.max(0, Math.round((Number(rect.top) || 0) * dpr));
          var sw = Math.max(1, Math.round((Number(rect.width) || 0) * dpr));
          var sh = Math.max(1, Math.round((Number(rect.height) || 0) * dpr));
          // Clamp to the actual screenshot bounds: rect*DPR can overshoot
          // when the browser captures at a different scale than CSS DPR.
          sx = Math.min(sx, Math.max(0, img.width - 1));
          sy = Math.min(sy, Math.max(0, img.height - 1));
          sw = Math.max(1, Math.min(sw, img.width - sx));
          sh = Math.max(1, Math.min(sh, img.height - sy));
          var canvas = document.createElement("canvas");
          var maxW = 480;
          var scale = Math.min(1, maxW / sw);
          canvas.width = Math.max(1, Math.round(sw * scale));
          canvas.height = Math.max(1, Math.round(sh * scale));
          var ctx = canvas.getContext("2d", { willReadFrequently: true });
          ctx.drawImage(img, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
          var out = canvas.toDataURL("image/jpeg", 0.82);
          var comma = out.indexOf(",");
          resolve(comma >= 0 ? out.slice(comma + 1) : out);
        } catch (error) {
          reject(error);
        }
      };
      img.onerror = function () { reject(new Error("screenshot decode failed")); };
      img.src = dataUrl;
    });
  }

  async function captureFramesViaTab(tab, tainted) {
    var empty = { frames_base64: [], timestamps_sec: [], capture_source: "tab_capture" };
    if (!ext.tabs || typeof ext.tabs.captureVisibleTab !== "function" || !tab) {
      return empty;
    }
    var windowId = typeof tab.windowId === "number" ? tab.windowId : null;
    var rect = tainted.video_rect || {};
    var dpr = Number(tainted.device_pixel_ratio) || window.devicePixelRatio || 1;
    var baseTime = Number(tainted.current_time) || 0;
    var wanted = tainted.paused ? 1 : 2;
    var frames = [];
    var timestamps = [];
    for (var i = 0; i < wanted; i++) {
      if (i > 0) {
        await new Promise(function (resolve) { setTimeout(resolve, 600); });
      }
      try {
        var shot = await ext.tabs.captureVisibleTab(windowId, { format: "jpeg", quality: 82 });
        var cropped = await cropScreenshotToJpegBase64(shot, rect, dpr);
        if (cropped) {
          frames.push(cropped);
          timestamps.push(baseTime + i * 0.6);
        }
      } catch (error) {
        break;
      }
    }
    return { frames_base64: frames, timestamps_sec: timestamps, capture_source: "tab_capture" };
  }

  async function collectDeepfakeFrames(tab) {
    var empty = { frames_base64: [], timestamps_sec: [], capture_source: null, page_metadata: null, capture_error: null };
    if (!tab || typeof tab.id !== "number" || !ext.tabs || typeof ext.tabs.sendMessage !== "function") {
      return Object.assign({}, empty, { capture_error: "page messaging unavailable" });
    }
    var response = null;
    var timedOut = false;
    try {
      var messagePromise = ext.tabs.sendMessage(tab.id, {
        type: "DOOMFILTER_CAPTURE_FRAMES",
        count: 4,
        intervalMs: 800,
        maxWidth: 960,
        quality: 0.85
      });
      // Content capture budget is 2.4 s; race at 4 s so slow devices do not
      // lose frames to an early timeout (the old 2.6 s race vs a 2.9 s
      // content deadline silently fell through to the yt-dlp path).
      var timeoutPromise = new Promise(function (resolve) {
        setTimeout(function () { timedOut = true; resolve(null); }, 4000);
      });
      response = await Promise.race([messagePromise, timeoutPromise]);
    } catch (error) {
      return Object.assign({}, empty, { capture_error: "no content script on this tab" });
    }
    if (response && response.ok && Array.isArray(response.frames_base64) && response.frames_base64.length) {
      return {
        frames_base64: response.frames_base64.slice(0, 8),
        timestamps_sec: Array.isArray(response.timestamps_sec) ? response.timestamps_sec.slice(0, 8) : [],
        capture_source: "canvas",
        page_metadata: response.page_metadata || null,
        capture_error: null
      };
    }
    if (response && response.tainted) {
      // The screenshot fallback gets its own budget starting now (the 4 s
      // canvas race above has already resolved): 6 s for captureVisibleTab
      // round-trips, independent of the canvas deadline.
      var tabFrames = await Promise.race([
        captureFramesViaTab(tab, response),
        new Promise(function (resolve) {
          setTimeout(function () {
            resolve({ frames_base64: [], timestamps_sec: [], capture_source: "tab_capture" });
          }, 6000);
        })
      ]);
      tabFrames.page_metadata = response.page_metadata || null;
      tabFrames.capture_error = tabFrames.frames_base64.length ? null : "screenshot capture returned no frames";
      return tabFrames;
    }
    return Object.assign({}, empty, {
      page_metadata: (response && response.page_metadata) || null,
      capture_error: timedOut
        ? "capture timed out"
        : String((response && response.error) || "no frames")
    });
  }

  // Deepfake execution lives in the background worker so closing this popup
  // does not abort the scan; the worker persists the result for reopen.
  // Falls back to a direct popup fetch when the worker is unreachable.
  async function requestDeepfakeViaBackground(tabId, payload) {
    if (ext.runtime && typeof ext.runtime.sendMessage === "function") {
      try {
        var resp = await ext.runtime.sendMessage({
          type: "DOOMFILTER_DEEPFAKE_SCAN",
          tabId: tabId,
          url: payload.url,
          payload: payload,
          apiKey: state.apiKeyValue || ""
        });
        if (resp && resp.ok && resp.data) {
          return resp.data;
        }
        if (resp && resp.error) {
          throw new RequestError(String(resp.error), resp.errorCode || "bad_response");
        }
        // No listener answered usefully: fall through to direct fetch.
      } catch (error) {
        if (error instanceof RequestError) {
          throw error;
        }
        /* runtime unavailable (e.g. context invalidated): direct fetch below */
      }
    }
    return requestJson(
      "/analyze-deepfake",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      },
      ANALYZE_TIMEOUT_MS
    );
  }

  function stopDeepfakePoll() {
    if (state.deepfakePollTimer) {
      clearInterval(state.deepfakePollTimer);
      state.deepfakePollTimer = null;
    }
  }

  async function restoreDeepfakeState(tab) {
    if (!tab || typeof tab.id !== "number" || state.busy) {
      return;
    }
    if (!ext.runtime || typeof ext.runtime.sendMessage !== "function") {
      return;
    }
    var resp = null;
    try {
      resp = await ext.runtime.sendMessage({ type: "DOOMFILTER_GET_DEEPFAKE_STATE", tabId: tab.id });
    } catch (error) {
      return;
    }
    var saved = resp && resp.state;
    if (!saved || saved.url !== canonicalizeScanUrl(tab.url) || state.busy) {
      return;
    }
    if (saved.status === "running") {
      if (Array.isArray(saved.steps) && saved.steps.length) {
        renderPipelineSteps(saved.steps);
      }
      setStatus("loading", "Detecting deepfake\u2026", "A deepfake scan is running in the background for this video\u2026");
      stopDeepfakePoll();
      state.deepfakePollTimer = setInterval(function () {
        if (!state.activeTab || state.activeTab.id !== tab.id) {
          stopDeepfakePoll();
          return;
        }
        restoreDeepfakeState(tab).catch(function () {});
      }, 2000);
      return;
    }
    stopDeepfakePoll();
    if (saved.status === "complete" && saved.data && saved.data.deepfake_analysis) {
      var analysis = saved.data.deepfake_analysis;
      state.lastDeepfakeAnalysis = analysis;
      renderForensics(analysis);
      var restoredTriggers = Array.isArray(saved.data.triggers)
        ? saved.data.triggers
        : (saved.data.deepfake_trigger ? [saved.data.deepfake_trigger] : []);
      renderVerdictReport({
        pipeline: "deepfake",
        deepfake_analysis: analysis,
        triggers: restoredTriggers
      }, { updatedAt: saved.updatedAt });
      setBusy(false, null);
      setStatus(
        "success",
        "Deepfake check ready: " + String(analysis.verdict || "UNKNOWN").replace(/_/g, " "),
        analysis.reason || "Background deepfake scan completed."
      );
    } else if (saved.status === "error" && saved.error) {
      setStatus("error", "Deepfake scan failed", String(saved.error));
    }
  }

  async function handleDeepfakeClick() {
    if (state.busy) {
      return;
    }
    var tab = state.activeTab;
    var info = state.tabInfo;
    if (!tab || typeof tab.url !== "string" || !(info.deepfakeSupported || info.scanSupported)) {
      setStatus("error", "Open a video first", info.detail || "This tab can't be deepfake-scanned.");
      return;
    }

    // Precision flow: open the on-video ROI studio and close the popup so
    // the whole player is unobstructed. Picker failures are explicit
    // errors now — never a silent fallthrough to a different scan path.
    var pickerOpened = false;
    var pickerFailReason = "";
    try {
      await ensureContentScript(tab.id);
      var pickerAck = await ext.tabs.sendMessage(tab.id, {
        type: "DOOMFILTER_OPEN_ROI_PICKER",
        url: state.resolvedVideoUrl || canonicalizeScanUrl(tab.url),
        video_title: cleanVideoTitle(tab) || undefined,
        apiKey: state.apiKeyValue || undefined
      });
      pickerOpened = Boolean(pickerAck && pickerAck.ok);
      if (!pickerOpened) {
        pickerFailReason = (pickerAck && pickerAck.error) || "no playable video found on this tab";
      }
    } catch (pickerError) {
      pickerFailReason = friendlyError(pickerError);
    }
    if (pickerOpened) {
      window.close();
      return;
    }
    renderPipelineSteps([{
      step_id: "roi",
      status: "error",
      message: "ROI picker failed to open: " + pickerFailReason,
      elapsed_sec: 0
    }]);
    setStatus(
      "error",
      "ROI picker couldn't open",
      pickerFailReason + " Reload the page, play the video, and try Detect Deepfake again."
    );
    return;

    var seq = ++state.actionSeq;
    var tabId = tab.id;
    var requestUrl = canonicalizeScanUrl(state.resolvedVideoUrl || tab.url);
    var startedAt = Date.now();

    clearStatusTimers();
    state.lastDeepfakeAnalysis = null;
    resetScanProgress();
    renderPipelineSteps([{
      step_id: "deepfake",
      status: "running",
      message: "Deepfake forensics: probing video and sampling windows for faces\u2026",
      elapsed_sec: 0
    }]);
    setBusy(true, "deepfake");
    setForensicsAnalyzing();
    setStatus(
      "loading",
      "Detecting deepfake\u2026",
      "Sampling video windows and scoring faces with the ViT deepfake model. (0:00)"
    );

    state.elapsedTimer = setInterval(function () {
      if (seq !== state.actionSeq || !state.busy) {
        return;
      }
      var elapsedSec = Math.floor((Date.now() - startedAt) / 1000);
      setStatus(
        "loading",
        "Detecting deepfake\u2026",
        "Running face + lip-sync forensics on the sampled video windows\u2026 (" + formatTime(elapsedSec) + ")"
      );
      renderPipelineSteps([{
        step_id: "deepfake",
        status: "running",
        message: "Deepfake forensics: analyzing sampled face crops\u2026",
        elapsed_sec: elapsedSec
      }]);
    }, 500);

    try {
      var captured = await collectDeepfakeFrames(tab);
      if (seq !== state.actionSeq) {
        return;
      }
      if (!captured.frames_base64.length) {
        // Explicit failure instead of a silent yt-dlp download (which 403s
        // on YouTube and login-walls on X/Instagram).
        throw new RequestError(
          "No frames could be captured from the playing video (" +
            (captured.capture_error || "unknown") +
            "). Play the video, keep this tab visible, and try Detect Deepfake again.",
          "no_frames"
        );
      }
      var deepfakePayload = {
        url: requestUrl,
        video_title: cleanVideoTitle(tab) || undefined
      };
      deepfakePayload.video_frames = captured.frames_base64.slice(0, 8);
      deepfakePayload.frame_timestamps_sec = captured.timestamps_sec.slice(0, 8);
      deepfakePayload.capture_source = captured.capture_source || undefined;
      if (captured.page_metadata) {
        deepfakePayload.page_metadata = captured.page_metadata;
      }
      var data = await requestDeepfakeViaBackground(tabId, deepfakePayload);
      if (seq !== state.actionSeq) {
        return;
      }
      if (!data || !data.deepfake_analysis || typeof data.deepfake_analysis !== "object") {
        throw new RequestError("Deepfake analysis response was malformed.", "bad_response");
      }
      clearStatusTimers();

      var analysis = data.deepfake_analysis;
      var triggers = Array.isArray(data.triggers)
        ? data.triggers
        : (data.deepfake_trigger ? [data.deepfake_trigger] : []);
      var timeline = {
        url: requestUrl,
        pipeline: "deepfake",
        deepfake_status: String(analysis.status || data.deepfake_status || "COMPLETED"),
        deepfake_analysis: analysis,
        triggers: triggers
      };
      renderForensics(analysis);
      renderVerdictReport(timeline);
      renderPipelineSteps([{
        step_id: "deepfake",
        status: "done",
        message:
          "Deepfake forensics: " + String(analysis.verdict || "UNKNOWN").replace(/_/g, " ") +
          (triggers.length ? " \u2014 checkpoint armed" : ""),
        elapsed_sec: Math.floor((Date.now() - startedAt) / 1000)
      }]);
      maybeFireLightning();

      var verdict = String(analysis.verdict || "UNKNOWN").toUpperCase();
      var risk = verdict === "DEEPFAKE_DETECTED" || verdict === "SUSPICIOUS_MANIPULATION";
      var ensembleNote = "";
      var aiPct = Number(analysis.ai_generated_score);
      var facePct = Number(analysis.face_swap_score);
      var ensembleParts = [];
      if (Number.isFinite(aiPct)) ensembleParts.push("AI-generated " + Math.floor(Math.max(0, Math.min(1, aiPct)) * 100) + "%");
      if (Number.isFinite(facePct)) ensembleParts.push("Face-swap " + Math.floor(Math.max(0, Math.min(1, facePct)) * 100) + "%");
      if (analysis.capture_source) ensembleParts.push("via " + String(analysis.capture_source));
      if (ensembleParts.length) ensembleNote = " " + ensembleParts.join(" \u00b7 ") + ".";
      var armNote = "";
      if (triggers.length) {
        try {
          var arm = await armTab(tabId, timeline);
          if (seq !== state.actionSeq) {
            return;
          }
          var triggerSec = Number(triggers[0] && triggers[0].trigger_sec);
          armNote = arm && arm.videoFound
            ? " Overlay checkpoint armed at " + formatTime(Number.isFinite(triggerSec) ? triggerSec : 0) + "."
            : " Start the video to arm the overlay checkpoint.";
        } catch (armError) {
          armNote = " Result ready, but the overlay could not attach: " + friendlyError(armError);
        }
      }
      if (seq !== state.actionSeq) {
        return;
      }
      if (risk) {
        setStatus(
          "error",
          verdict === "DEEPFAKE_DETECTED" ? "Deepfake detected" : "Suspicious manipulation",
          (analysis.reason || "Face and lip-sync forensics flagged manipulation.") + ensembleNote + armNote
        );
      } else if (verdict === "NO_FACE_DETECTED") {
        setStatus(
          "success",
          "No face detected",
          "No clear face was found in the sampled windows, so deepfake detection is inconclusive." + ensembleNote + armNote
        );
      } else {
        setStatus(
          "success",
          "No deepfake detected",
          (analysis.reason || "The sampled faces look authentic.") + ensembleNote + armNote
        );
      }
    } catch (error) {
      if (seq !== state.actionSeq || (error && error.code === "aborted")) {
        return;
      }
      clearStatusTimers();
      renderPipelineSteps([]);
      setStatus("error", "Deepfake scan failed", friendlyError(error));
      setForensicsPanel("FAILED", "\u2014", "unknown", "\u2014", "unknown", false);
    } finally {
      clearStatusTimers();
      if (seq === state.actionSeq) {
        setBusy(false, null);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Active tab + settings lifecycle
  // -------------------------------------------------------------------------

  async function getActiveTab() {
    var tabs = await ext.tabs.query({ active: true, currentWindow: true });
    return Array.isArray(tabs) && tabs.length ? tabs[0] : null;
  }

  function signatureFor(tab) {
    if (!tab) {
      return "";
    }
    return String(tab.id) + "|" + (typeof tab.url === "string" ? tab.url : "");
  }

  // X/IG feed pages are not canonical video URLs, but the visible feed
  // <video> is scannable: ping content for its permalink. With a permalink
  // both actions enable; without one, Detect Deepfake (pure browser-frame
  // capture) still enables while fact-check stays gated.
  async function probeFeedVideo(tab) {
    var info = state.tabInfo;
    if (!tab || typeof tab.id !== "number" || !info || info.scanSupported) {
      return;
    }
    if (info.platform !== "x" && info.platform !== "instagram") {
      return;
    }
    if (!ext.tabs || typeof ext.tabs.sendMessage !== "function") {
      return;
    }
    var pong = null;
    try {
      pong = await ext.tabs.sendMessage(tab.id, { type: "DOOMFILTER_PING" });
    } catch (error) {
      return;
    }
    if (!pong || !pong.ok || !pong.videoFound) {
      return;
    }
    if (state.activeTab !== tab) {
      return;
    }
    var resolved = typeof pong.resolvedVideoUrl === "string" && pong.resolvedVideoUrl ? pong.resolvedVideoUrl : null;
    state.resolvedVideoUrl = resolved;
    state.tabInfo = Object.assign({}, info, {
      deepfakeSupported: true,
      scanSupported: Boolean(resolved),
      platformLabel: info.platform === "x" ? "X \u00b7 FEED VIDEO" : "INSTAGRAM \u00b7 REEL",
      detail: resolved
        ? "Feed video ready: fact-check or detect deepfakes on the visible video."
        : "Detect Deepfake works on this feed video. Open the post or reel to fact-check it."
    });
    renderTab();
    syncControls();
  }

  async function refreshActiveTab() {
    var tab = null;
    try {
      tab = await getActiveTab();
    } catch (error) {
      tab = null;
    }

    var changed = signatureFor(tab) !== signatureFor(state.activeTab);
    state.activeTab = tab;
    state.tabInfo = inspectTabUrl(tab && typeof tab.url === "string" ? tab.url : "");
    renderTab();

    if (changed) {
      // Cancel any request that belonged to a previous tab/URL.
      state.actionSeq += 1;
      stopDeepfakePoll();
      clearStatusTimers();
      if (state.abortController) {
        try {
          state.abortController.abort();
        } catch (error) {
          /* ignore */
        }
        state.abortController = null;
      }
      setBusy(false, null);
      state.resolvedVideoUrl = null;
      state.lastTimeline = null;
      state.resultIsDeepfake = null;
      state.resultUpdatedAt = 0;
      clearScanError();
      setPopupPhase("idle");
      if (els.verdictReportPanel) {
        els.verdictReportPanel.hidden = true;
      }
      if (els.verdictReportList) {
        els.verdictReportList.textContent = "";
      }
      syncControls();
      state.lastDeepfakeAnalysis = null;
      resetForensics();
      setDefaultStatus();
    } else {
      syncControls();
    }
    probeFeedVideo(tab).catch(function () {});
    // Surface a background deepfake scan persisted for this tab (e.g. the
    // popup was closed mid-scan and reopened).
    restoreDeepfakeState(tab).catch(function () {});
  }

  function updateSettingInStorage(enabled) {
    try {
      var result = ext.storage.local.set({ autoPauseVoice: enabled });
      if (result && typeof result.catch === "function") {
        result.catch(handleSettingError);
      }
    } catch (error) {
      handleSettingError();
    }
  }

  function handleSettingError() {
    setStatus("error", "Setting not saved", "Couldn't save Auto-Pause & Voice Readout. Try toggling it again.");
  }

  async function loadSettings() {
    try {
      var stored = await ext.storage.local.get({ autoPauseVoice: true, doomfilterApiKey: "" });
      applyToggleUI(stored.autoPauseVoice !== false);
      state.apiKeyValue = typeof stored.doomfilterApiKey === "string" ? stored.doomfilterApiKey.trim() : "";
      if (els.apiKeyInput) {
        els.apiKeyInput.value = state.apiKeyValue;
      }
    } catch (error) {
      applyToggleUI(true);
    }
  }

  function persistApiKey(value) {
    try {
      var result = ext.storage.local.set({ doomfilterApiKey: value });
      if (result && typeof result.catch === "function") {
        result.catch(function () {});
      }
    } catch (error) {
      /* The in-memory value still applies to this popup session. */
    }
  }

  async function handleAudioFile(file) {
    if (!els.audioCheckResult || !file) {
      return;
    }
    var resultEl = els.audioCheckResult;
    var fileLabel = String(file.name || "Audio clip").trim().slice(0, 80) || "Audio clip";
    if (file.size > 15 * 1024 * 1024) {
      resultEl.textContent = "\"" + fileLabel + "\" is larger than 15 MB.";
      resultEl.dataset.kind = "danger";
      return;
    }
    resultEl.textContent = "Checking \"" + fileLabel + "\" for voice cloning\u2026";
    delete resultEl.dataset.kind;
    if (els.audioFileInput) {
      els.audioFileInput.disabled = true;
      els.audioFileInput.value = "";
    }
    try {
      var dataUrl = await new Promise(function (resolve, reject) {
        var reader = new FileReader();
        reader.onload = function () { resolve(String(reader.result || "")); };
        reader.onerror = function () { reject(new Error("Could not read the selected audio file.")); };
        reader.readAsDataURL(file);
      });
      var comma = dataUrl.indexOf(",");
      var audioBase64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
      var data = await requestJson(
        "/analyze-audio",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ audio_base64: audioBase64, filename: file.name || undefined })
        },
        120000
      );
      var verdict = String((data && data.verdict) || "UNKNOWN").replace(/_/g, " ");
      var fake = Number(data && data.fake_probability);
      var real = Number(data && data.real_probability);
      var pctText = "";
      if (Number.isFinite(fake)) pctText += " Fake " + Math.round(Math.max(0, Math.min(1, fake)) * 100) + "%";
      if (Number.isFinite(real)) pctText += " \u00b7 Real " + Math.round(Math.max(0, Math.min(1, real)) * 100) + "%";
      var tagSuffix = data && Array.isArray(data.forensic_tags) && data.forensic_tags.length ? " \u00b7 " + data.forensic_tags.join(" \u00b7 ") : "";
      resultEl.textContent = "\"" + fileLabel + "\" \u2014 " + verdict + pctText + (data && data.duration_sec ? " \u00b7 " + Number(data.duration_sec).toFixed(1) + "s analyzed" : "") + tagSuffix;
      if (verdict.indexOf("CLONE") >= 0 || verdict.indexOf("SUSPICIOUS") >= 0) {
        resultEl.dataset.kind = "danger";
      } else if (data && data.status === "COMPLETED") {
        resultEl.dataset.kind = "safe";
      } else {
        delete resultEl.dataset.kind;
      }
    } catch (error) {
      resultEl.textContent = friendlyError(error);
      resultEl.dataset.kind = "danger";
    } finally {
      if (els.audioFileInput) {
        els.audioFileInput.disabled = false;
      }
    }
  }

  function bindEvents() {
    els.scanBtn.addEventListener("click", function () {
      handleScanClick();
    });
    els.deepfakeBtn.addEventListener("click", function () {
      handleDeepfakeClick();
    });

    if (els.videoPreviewImg) {
      els.videoPreviewImg.addEventListener("error", function () {
        els.videoPreviewImg.hidden = true;
        if (els.previewFallback) {
          els.previewFallback.hidden = false;
        }
      });
    }

    if (els.floatBtn) {
      els.floatBtn.addEventListener("click", async function () {
        if (!state.lastTimeline) {
          setStatus("idle", "No scan yet", "Run a scan first, then pop the report out as a floating widget.");
          return;
        }
        if (!state.activeTab || !state.activeTab.id || !ext.scripting) {
          setStatus("error", "Cannot float here", "Open a normal webpage tab to float DoomFilter.");
          return;
        }
        try {
          await ext.scripting.executeScript({
            target: { tabId: state.activeTab.id },
            func: mountDraggableDoomWidget,
            args: [state.lastTimeline]
          });
          window.close();
        } catch (err) {
          setStatus("error", "Cannot float here", "Open a normal webpage tab to float DoomFilter.");
        }
      });
    }

    if (els.advancedToggle && els.advancedPanel) {
      els.advancedToggle.addEventListener("click", function () {
        var opening = !els.advancedPanel.classList.contains("is-open");
        els.advancedPanel.classList.toggle("is-open", opening);
        els.advancedPanel.hidden = !opening;
        els.advancedToggle.setAttribute("aria-expanded", opening ? "true" : "false");
      });
    }

    if (els.audioFileInput) {
      els.audioFileInput.addEventListener("change", function () {
        var picked = els.audioFileInput.files && els.audioFileInput.files[0];
        if (picked) {
          handleAudioFile(picked);
        }
      });
    }

    if (els.apiKeyInput) {
      els.apiKeyInput.addEventListener("change", function () {
        state.apiKeyValue = String(els.apiKeyInput.value || "").trim();
        persistApiKey(state.apiKeyValue);
      });
    }

    els.autoPauseToggle.addEventListener("change", function () {
      var enabled = Boolean(els.autoPauseToggle.checked);
      applyToggleUI(enabled);
      updateSettingInStorage(enabled);
    });

    if (ext.tabs && ext.tabs.onActivated) {
      ext.tabs.onActivated.addListener(function () {
        refreshActiveTab();
      });
    }
    if (ext.tabs && ext.tabs.onUpdated) {
      ext.tabs.onUpdated.addListener(function (tabId, changeInfo) {
        if (!state.activeTab || tabId !== state.activeTab.id) {
          return;
        }
        if (changeInfo.url || changeInfo.status === "complete") {
          refreshActiveTab();
        }
      });
    }
    if (ext.storage && ext.storage.onChanged) {
      ext.storage.onChanged.addListener(function (changes, areaName) {
        // Only the settings key below matters here; background heartbeat
        // writes (_doomfilterHeartbeat) must stay silent in the popup.
        if (areaName !== "local" || !changes || !changes.autoPauseVoice) {
          return;
        }
        if (Object.prototype.hasOwnProperty.call(changes, "autoPauseVoice")) {
          applyToggleUI(changes.autoPauseVoice.newValue !== false);
        }
      });
    }
  }

  async function init() {
    if (state.initialized) {
      return;
    }
    state.initialized = true;
    cacheElements();
    resetForensics();
    applyToggleUI(true);
    bindEvents();
    loadSettings();
    refreshHealthStatus();
    await refreshActiveTab();
    // Reattach to a still-running (or just-completed) background scan for
    // this tab so reopening the popup resumes live progress + report.
    try {
      var tab = state.activeTab;
      var info = state.tabInfo;
      if (tab && tab.id && info && info.scanSupported) {
        var existingScan = await fetchBackgroundScanState(tab.id);
        var scanUrl = canonicalizeScanUrl(tab.url);
        if (existingScan && existingScan.url === scanUrl && isLiveBackgroundScan(existingScan)) {
          attachToBackgroundScan(tab, existingScan);
        } else if (existingScan && existingScan.url === scanUrl && existingScan.status === "complete") {
          state.lightningFiredForScan = true; // don't flash for a scan finished before reopening
          applyScanState(existingScan, ++state.actionSeq);
        }
      }
    } catch (error) {
      /* background resume is best-effort; manual scan still works */
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
