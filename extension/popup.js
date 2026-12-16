/* DoomCheck popup controller (Manifest V3, Chrome + Firefox). */
(function () {
  "use strict";

  var ext = globalThis.browser || globalThis.chrome;

  var BACKEND_URL = "http://127.0.0.1:8000";
  var ANALYZE_TIMEOUT_MS = 15 * 60 * 1000;
  var DEMO_TIMEOUT_MS = 30 * 1000;
  var VERIFY_HINT_DELAY_MS = 4500;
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
      demoSupported: false,
      detail: "Open a YouTube, X, or Instagram video to scan."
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
        demoSupported: false,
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
        demoSupported: true,
        detail: videoId
          ? "Ready to scan this YouTube video."
          : "Open an individual video or Short to enable scanning. The demo overlay still works on any page with a video."
      };
    }

    if (host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com")) {
      var isPost = /\/status(?:es)?\/[^/]+/.test(url.pathname);
      return {
        platform: "x",
        platformLabel: isPost ? "X / TWITTER" : "X / TWITTER · NO POST",
        scanSupported: isPost,
        demoSupported: true,
        detail: isPost
          ? "Ready to scan this X video post."
          : "Open an individual post with a video to enable scanning. The demo overlay still works on any page with a video."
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
        demoSupported: true,
        detail: isInstagramVideo
          ? "Ready to scan this Instagram reel or video post."
          : "Open an individual reel or video post to enable scanning. The demo overlay still works on any page with a video."
      };
    }

    return {
      platform: "other",
      platformLabel: "OTHER PAGE",
      scanSupported: false,
      demoSupported: true,
      detail: "Scanning supports YouTube, X/Twitter, and Instagram videos. The demo overlay still works on any page with a video."
    };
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
    els.demoBtn = document.getElementById("demoBtn");
    els.scanBtnLabel = els.scanBtn.querySelector(".btn-label");
    els.demoBtnLabel = els.demoBtn.querySelector(".btn-label");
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
  }

  function clearStatusTimers() {
    state.statusTimers.forEach(function (timer) {
      clearTimeout(timer);
    });
    state.statusTimers = [];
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
      setStatus("idle", "Ready to scan.", "Fetch timestamped transcript, verify claims live, and arm auto-pausing checkpoints.");
    } else if (info.demoSupported) {
      setStatus("idle", "Demo available.", info.detail);
    } else {
      setStatus("idle", "Scanning unavailable.", info.detail);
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
  }

  function resetForensics() {
    if (els.forensicsPanel) {
      els.forensicsPanel.dataset.state = "idle";
    }
    setForensicsPanel("NOT RUN", "—", "unknown", "—", "unknown", false);
  }

  function setForensicsAnalyzing() {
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
    return " • " + String(Math.round(clamped * 100)) + "%";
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

  function renderVerdictReport(timeline) {
    state.lastTimeline = timeline || null;
    var panel = document.getElementById("verdictReportPanel");
    var pill = document.getElementById("verdictSummaryPill");
    var list = document.getElementById("verdictReportList");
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
    var isDeepfake = dfVerdict === "DEEPFAKE_DETECTED" || dfVerdict === "SUSPICIOUS_MANIPULATION";

    if (hasFalse || isDeepfake) {
      pill.textContent = isDeepfake ? "DEEPFAKE / FALSE" : "FALSE CLAIMS";
      pill.dataset.kind = "danger";
    } else if (hasMisleading) {
      pill.textContent = "MISLEADING";
      pill.dataset.kind = "danger";
    } else if (hasVerified) {
      pill.textContent = "VERIFIED TRUE";
      pill.dataset.kind = "safe";
    } else {
      pill.textContent = "NO FLAGGED CLAIMS";
      pill.dataset.kind = "safe";
    }

    list.textContent = "";
    if (!triggers.length) {
      var empty = document.createElement("div");
      empty.className = "verdict-item";
      empty.textContent = "No checkable or misleading claims were flagged in this video.";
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
          t.sources.slice(0, 2).forEach(function (s) {
            if (s && s.url) {
              var a = document.createElement("a");
              a.href = s.url;
              a.target = "_blank";
              a.rel = "noopener noreferrer";
              a.textContent = "SOURCE OF TRUTH: " + (s.title || s.url);
              srcs.appendChild(a);
            }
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
        moreBtn.textContent = "Load More (" + (triggers.length - initialCount) + ") · Swipe to View All";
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

  function renderForensics(analysis) {
    if (!els.forensicsPanel) {
      return;
    }
    if (!analysis || typeof analysis !== "object") {
      resetForensics();
      return;
    }
    triggerDoomLightning();
    var status = String(analysis.status || "").toUpperCase();
    var verdict = String(analysis.verdict || "").toUpperCase();
    var lipStatus = String(analysis.lip_sync_status || "").toUpperCase();
    var score = Number(analysis.deepfake_score);
    var risk =
      verdict === "DEEPFAKE_DETECTED" ||
      verdict === "SUSPICIOUS_MANIPULATION";
    els.forensicsPanel.dataset.state = status ? status.toLowerCase() : "unknown";
    els.forensicsPanel.dataset.risk = risk ? "true" : "false";

    var stateText = verdict && verdict !== "UNKNOWN" ? verdict.replace(/_/g, " ") : status || "NOT RUN";
    els.forensicsState.textContent = stateText;
    var reasonEl = document.getElementById("forensicsReason");
    if (reasonEl) {
      reasonEl.textContent = analysis.reason ? String(analysis.reason) : "";
    }

    if (status === "FAILED" || status === "SKIPPED" || verdict === "UNKNOWN") {
      els.faceIntegrityValue.textContent = "—";
      els.faceIntegrityValue.dataset.kind = "unknown";
    } else if (verdict === "NO_FACE_DETECTED") {
      els.faceIntegrityValue.textContent = "NO FACE";
      els.faceIntegrityValue.dataset.kind = "unknown";
    } else if (Number.isFinite(score)) {
      var faceRisk = risk || score >= 0.45;
      els.faceIntegrityValue.textContent = (faceRisk ? "DEEPFAKE RISK" : "REAL") + formatForensicsPercent(score);
      els.faceIntegrityValue.dataset.kind = faceRisk ? "risk" : "real";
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
    if (risk) {
      els.forensicsPanel.dataset.risk = "true";
    }
  }

  function syncControls() {
    var info = state.tabInfo;
    els.scanBtn.disabled = state.busy || !info.scanSupported;
    els.demoBtn.disabled = state.busy || !info.demoSupported;

    els.scanBtn.title = info.scanSupported
      ? state.busy
        ? "Working…"
        : "Scan this artifact for misinformation and deepfakes"
      : info.detail;
    els.demoBtn.title = info.demoSupported
      ? state.busy
        ? "Working…"
        : "Load three demo checkpoints onto the current video"
      : "Open a normal webpage with an HTML5 video to test the overlay.";
  }

  function setBusy(busy, action) {
    state.busy = Boolean(busy);
    state.activeAction = state.busy ? action || null : null;
    var scanning = state.busy && action === "scan";
    var demoing = state.busy && action === "demo";
    els.scanBtn.classList.toggle("is-busy", scanning);
    els.demoBtn.classList.toggle("is-busy", demoing);
    els.scanBtn.setAttribute("aria-busy", scanning ? "true" : "false");
    els.demoBtn.setAttribute("aria-busy", demoing ? "true" : "false");
    els.scanBtnLabel.textContent = scanning ? "Scanning…" : "Scan the Artifact";
    els.demoBtnLabel.textContent = demoing ? "Arming demo…" : "Test Demo Overlay";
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

  function renderTab() {
    var tab = state.activeTab;
    var rawUrl = tab && typeof tab.url === "string" ? tab.url : "";
    els.tabUrl.textContent = rawUrl || "No URL available for this tab.";
    els.tabUrl.title = rawUrl || "";
    els.platformPill.textContent = state.tabInfo.platformLabel;
    els.platformPill.dataset.kind = state.tabInfo.platform;
    els.platformPill.dataset.ready = state.tabInfo.scanSupported ? "true" : "false";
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
      return "Can't reach the DoomCheck backend. Start it with: cd backend && python main.py";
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
        response = await fetch(BACKEND_URL + path, fetchOptions);
      } catch (error) {
        if (error && error.name === "AbortError") {
          if (timedOut) {
            throw new RequestError("The backend took too long to respond. Try a shorter video or check the server.", "timeout");
          }
          throw new RequestError("Cancelled.", "aborted");
        }
        throw new RequestError("Can't reach the DoomCheck backend. Start it with: cd backend && python main.py", "offline");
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
        "The request to the DoomCheck backend failed: " + (error && error.message ? error.message : "unknown error"),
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
        files: ["assets/stickers.js", "content.js"]
      });
    } catch (error) {
      var message = error && error.message ? error.message : String(error);
      if (/cannot access|chrome:\/\/|extensions gallery|web store|missing host permission|permission|not allowed|about:/i.test(message)) {
        throw new RequestError(
          "This page blocks extensions. Open a YouTube, X, or Instagram video (or any normal webpage with a video for the demo) and try again.",
          "inject"
        );
      }
      throw new RequestError("Could not inject the overlay script: " + message, "inject");
    }
  }

  async function armTab(tabId, timeline, demo) {
    await ensureContentScript(tabId);
    var response;
    try {
      response = await ext.tabs.sendMessage(tabId, {
        type: "DOOMFILTER_ARM",
        timeline: timeline,
        demo: Boolean(demo)
      });
    } catch (error) {
      var message = error && error.message ? error.message : String(error);
      throw new RequestError("The overlay script did not respond. Reload the page and try again. (" + message + ")", "arm");
    }
    if (!response || !response.ok) {
      throw new RequestError(response && response.error ? response.error : "DoomCheck could not arm this page.", "arm");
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
  function extractYouTubeTimedtextInPage() {
    return (async function () {
      try {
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
        // Prefer ANDROID Innertube tracks: WEB player tracks are currently
        // served with exp=xpe PoToken signatures that fetch as empty bodies.
        try {
          var apiKey = window.ytcfg && typeof window.ytcfg.get === "function" ? window.ytcfg.get("INNERTUBE_API_KEY") : "";
          var videoId = new URLSearchParams(window.location.search).get("v") || (window.location.pathname.split("/")[2] || "");
          if (apiKey && videoId) {
            var innertubeResponse = await fetch("https://www.youtube.com/youtubei/v1/player?key=" + encodeURIComponent(apiKey), {
              method: "POST",
              credentials: "same-origin",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ context: { client: { clientName: "ANDROID", clientVersion: "20.10.38" } }, videoId: videoId })
            });
            if (innertubeResponse.ok) {
              var innertubeData = await innertubeResponse.json();
              var innertubeTracks =
                innertubeData &&
                innertubeData.captions &&
                innertubeData.captions.playerCaptionsTracklistRenderer &&
                innertubeData.captions.playerCaptionsTracklistRenderer.captionTracks;
              if (innertubeTracks && innertubeTracks.length) {
                tracks = innertubeTracks;
              }
            }
          }
        } catch (innertubeError) {
          /* Fall back to the player-response tracks below. */
        }

        if (!tracks || !tracks.length) {
          return { error: "No captions available for this video" };
        }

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

        var track = tracks[0];
        var bestScore = trackScore(track);
        for (var i = 1; i < tracks.length; i += 1) {
          var candidateScore = trackScore(tracks[i]);
          if (candidateScore > bestScore) {
            bestScore = candidateScore;
            track = tracks[i];
          }
        }
        if (!track.baseUrl) {
          return { error: "Caption track has no baseUrl" };
        }

        var separator = track.baseUrl.indexOf("?") === -1 ? "?" : "&";
        // Prefer JSON3: MAIN-world DOMParser is blocked by YouTube Trusted
        // Types, so SRV3/XML needs the regex fallback below.
        var url = track.baseUrl.indexOf("fmt=srv3") !== -1 ? track.baseUrl.replace("fmt=srv3", "fmt=json3") : track.baseUrl;
        if (!/[?&]fmt=/.test(url)) {
          url += separator + "fmt=json3";
        }
        var response = await fetch(url, { credentials: "same-origin" });
        if (!response.ok) {
          return { error: "Timedtext fetch failed: HTTP " + response.status };
        }
        var body = await response.text();
        if (!body || body.trim().length < 2) {
          var retryUrl = track.baseUrl;
          if (retryUrl === url) {
            retryUrl = track.baseUrl.indexOf("fmt=srv3") !== -1 ? track.baseUrl.replace("fmt=srv3", "fmt=json3") : track.baseUrl + separator + "fmt=json3";
          }
          if (retryUrl !== url) {
            var retryResponse = await fetch(retryUrl, { credentials: "same-origin" });
            if (retryResponse.ok) {
              body = await retryResponse.text();
            }
          }
        }
        if (!body || body.trim().length < 2) {
          return { error: "Empty transcript response from YouTube" };
        }

        var rows = [];
        var trimmed = body.trim();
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
          // DOMParser is blocked by YouTube Trusted Types in MAIN world;
          // parse SRV3 <p>/<text> nodes with a small regex decoder instead.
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
        } else {
          return { error: "Unexpected transcript format" };
        }

        rows.sort(function (a, b) {
          return a.start - b.start;
        });
        var segments = rows.map(function (row, index) {
          var end = row.end;
          if (end === null || end <= row.start) {
            var next = rows[index + 1];
            end = next && next.start > row.start ? next.start : row.start + 2;
          }
          return { start: row.start, end: end, text: row.text };
        });
        if (!segments.length) {
          return { error: "Transcript contained no segments" };
        }
        return { segments: segments, language: track.languageCode || "" };
      } catch (error) {
        return { error: error && error.message ? error.message : String(error) };
      }
    })();
  }

  async function fetchYouTubeTimedtextTranscript(tabId) {
    if (!ext.scripting || typeof ext.scripting.executeScript !== "function" || !ext.tabs) {
      return null;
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
        }, 4000);
      });
      var result = await Promise.race([injection, timedOut]);
      var payload = result && result[0] ? result[0].result : null;
      if (!payload || payload.error) {
        return null;
      }
      var segments = sanitizeExtensionSegments(payload.segments);
      return segments.length >= 3 ? { segments: segments, source: "youtube-timedtext" } : null;
    } catch (error) {
      return null;
    }
  }

  async function fetchLiveCaptionTranscript(tabId) {
    if (!ext.tabs || typeof ext.tabs.sendMessage !== "function") {
      return null;
    }
    try {
      var response = await ext.tabs.sendMessage(tabId, { type: "DOOMFILTER_GET_LIVE_CAPTIONS" });
      if (!response || response.ok === false) {
        return null;
      }
      var segments = sanitizeExtensionSegments(response.segments);
      return segments.length >= 3 ? { segments: segments, source: "live-captions" } : null;
    } catch (error) {
      return null;
    }
  }

  async function collectExtensionTranscript(tabId, platform) {
    if (platform === "youtube") {
      var timedtext = await fetchYouTubeTimedtextTranscript(tabId);
      if (timedtext) {
        return timedtext;
      }
    }
    return fetchLiveCaptionTranscript(tabId);
  }

  // -------------------------------------------------------------------------
  // Actions: Scan + Demo
  // -------------------------------------------------------------------------

  async function handleScanClick() {
    if (state.busy) {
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
    var requestUrl = tab.url;

    clearStatusTimers();
    setBusy(true, "scan");
    setStatus("loading", "Fetching transcript...", "Pulling timestamped captions or transcribing the audio locally.");
    setForensicsAnalyzing();
    state.statusTimers.push(
      setTimeout(function () {
        if (seq !== state.actionSeq || !state.busy) {
          return;
        }
        setStatus(
          "loading",
          "Verifying claims...",
          "Transcribing if needed, extracting claims, searching the live web, and checking context."
        );
      }, VERIFY_HINT_DELAY_MS)
    );

    try {
      // Best-effort rescue transcript from the page itself. Backend captions
      // remain primary; trusted timedtext is only a fallback before Whisper.
      var extensionTranscript = null;
      try {
        extensionTranscript = await collectExtensionTranscript(tabId, info.platform);
      } catch (hintError) {
        extensionTranscript = null;
      }
      if (seq !== state.actionSeq) {
        return;
      }
      var analyzeBody = { url: requestUrl };
      if (extensionTranscript && extensionTranscript.segments && extensionTranscript.segments.length >= 3) {
        analyzeBody.transcript_segments = extensionTranscript.segments;
        analyzeBody.transcript_source = extensionTranscript.source;
      }
      var timeline = await requestJson(
        "/analyze",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(analyzeBody)
        },
        ANALYZE_TIMEOUT_MS
      );
      if (seq !== state.actionSeq) {
        return;
      }
      if (!timeline || !Array.isArray(timeline.triggers)) {
        throw new RequestError("Backend returned an unexpected timeline.", "bad_response");
      }
      renderForensics(timeline.deepfake_analysis);
      renderVerdictReport(timeline);

      clearStatusTimers();
      var count = timeline.triggers.length;
      if (count <= 0) {
        setStatus(
          "success",
          "Scan complete · No flagged claims",
          "No false or misleading claims were found in this video."
        );
      } else {
        setStatus(
          "success",
          "Scan complete · " + count + " claim(s) checked",
          "See the Final Conclusion & Sources below."
        );
      }
    } catch (error) {
      if (seq !== state.actionSeq || (error && error.code === "aborted")) {
        return;
      }
      clearStatusTimers();
      setStatus("error", "Scan failed", friendlyError(error));
      setForensicsPanel("FAILED", "—", "unknown", "—", "unknown", false);
    } finally {
      if (seq === state.actionSeq) {
        setBusy(false, null);
      }
    }
  }

  async function handleDemoClick() {
    if (state.busy) {
      return;
    }
    var tab = state.activeTab;
    var info = state.tabInfo;
    if (!tab || !info.demoSupported) {
      setStatus("error", "Open a webpage first", "The demo needs a regular webpage with an HTML5 video. Browser pages can't be scripted.");
      return;
    }

    var seq = ++state.actionSeq;
    var tabId = tab.id;

    clearStatusTimers();
    setBusy(true, "demo");
    setStatus("loading", "Loading demo timeline...", "Fetching three mock checkpoints from 127.0.0.1:8000/demo-timeline.");

    try {
      var timeline = await requestJson("/demo-timeline", { method: "GET" }, DEMO_TIMEOUT_MS);
      if (seq !== state.actionSeq) {
        return;
      }
      if (!timeline || !Array.isArray(timeline.triggers)) {
        throw new RequestError("Demo timeline is malformed.", "bad_response");
      }

      setStatus("loading", "Arming checkpoints...", "Attaching DoomCheck to the current video and cueing the demo.");
      var arm = await armTab(tabId, timeline, true);
      if (seq !== state.actionSeq) {
        return;
      }

      renderForensics(timeline.deepfake_analysis);
      renderVerdictReport(timeline);
      var count = Number.isFinite(Number(arm.checkpoints)) ? Number(arm.checkpoints) : timeline.triggers.length;
      if (arm.videoFound) {
        setStatus(
          "success",
          "Demo armed: " + count + " checkpoints ready",
          "Close this popup — playback cues to 0:08 and pauses at 0:10, 0:25, and 0:42."
        );
      } else {
        setStatus(
          "success",
          "Demo armed: " + count + " checkpoints ready",
          "No video detected yet. Start a video on this page; DoomCheck attaches automatically and cues the demo."
        );
      }
    } catch (error) {
      if (seq !== state.actionSeq || (error && error.code === "aborted")) {
        return;
      }
      setStatus("error", "Demo failed", friendlyError(error));
      setForensicsPanel("FAILED", "—", "unknown", "—", "unknown", false);
    } finally {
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
      syncControls();
      resetForensics();
      setDefaultStatus();
    } else {
      syncControls();
    }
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
      var stored = await ext.storage.local.get({ autoPauseVoice: true });
      applyToggleUI(stored.autoPauseVoice !== false);
    } catch (error) {
      applyToggleUI(true);
    }
  }

  function bindEvents() {
    els.scanBtn.addEventListener("click", handleScanClick);
    els.demoBtn.addEventListener("click", handleDemoClick);

    els.autoPauseToggle.addEventListener("change", function () {
      var enabled = Boolean(els.autoPauseToggle.checked);
      applyToggleUI(enabled);
      updateSettingInStorage(enabled);
    });

    var floatBtn = document.getElementById("floatBtn");
    if (floatBtn) {
      floatBtn.addEventListener("click", async function () {
        if (!state.activeTab || !state.activeTab.id || !ext.scripting) {
          return;
        }
        try {
          await ext.scripting.executeScript({
            target: { tabId: state.activeTab.id },
            func: mountDraggableDoomWidget,
            args: [state.lastTimeline || { triggers: [], deepfake_analysis: {} }],
          });
          window.close();
        } catch (err) {
          setStatus("error", "Cannot float here", "Open a normal webpage tab to float DoomCheck.");
        }
      });
    }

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
        if (areaName !== "local" || !changes) {
          return;
        }
        if (Object.prototype.hasOwnProperty.call(changes, "autoPauseVoice")) {
          applyToggleUI(changes.autoPauseVoice.newValue !== false);
        }
      });
    }
  }

  function mountDraggableDoomWidget(timeline) {
    var old = document.getElementById("doomcheck-floating-widget");
    if (old) old.remove();

    var box = document.createElement("div");
    box.id = "doomcheck-floating-widget";
    Object.assign(box.style, {
      position: "fixed",
      top: "24px",
      right: "24px",
      width: "360px",
      zIndex: "2147483647",
      background: "#030504",
      color: "#e8efe6",
      border: "1px solid rgba(57, 255, 20, 0.48)",
      borderRadius: "14px",
      boxShadow: "0 0 32px rgba(57, 255, 20, 0.25), 0 18px 42px rgba(0, 0, 0, 0.75)",
      fontFamily: "system-ui, -apple-system, sans-serif",
      fontSize: "12.5px",
      lineHeight: "1.45",
      overflow: "visible",
    });

    // 2s Dr. Doom green lightning flash
    var fx = document.createElement("div");
    Object.assign(fx.style, {
      position: "absolute",
      inset: "0",
      borderRadius: "14px",
      pointerEvents: "none",
      background: "radial-gradient(circle at 50% 35%, rgba(57, 255, 20, 0.34), rgba(3, 5, 4, 0.85) 75%)",
      transition: "opacity 0.6s ease-out",
      opacity: "1",
      zIndex: "2",
    });
    box.appendChild(fx);
    setTimeout(function () {
      fx.style.opacity = "0";
      setTimeout(function () { if (fx.parentNode) fx.remove(); }, 650);
    }, 1400);

    // Draggable header bar (Google-Meet-style portable handle)
    var head = document.createElement("div");
    Object.assign(head.style, {
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      padding: "10px 14px",
      background: "#070b07",
      borderBottom: "1px solid rgba(57, 255, 20, 0.22)",
      borderRadius: "14px 14px 0 0",
      cursor: "move",
      userSelect: "none",
    });

    var title = document.createElement("strong");
    title.textContent = "DOOMCHECK · PORTABLE SHIELD (DRAG ME)";
    title.style.color = "#39ff14";
    title.style.fontSize = "11px";
    title.style.letterSpacing = "0.08em";

    var closeBtn = document.createElement("button");
    closeBtn.textContent = "×";
    Object.assign(closeBtn.style, {
      background: "transparent",
      border: "none",
      color: "#8f9d8e",
      fontSize: "18px",
      cursor: "pointer",
      lineHeight: "1",
    });
    closeBtn.onclick = function () { box.remove(); };

    head.appendChild(title);
    head.appendChild(closeBtn);
    box.appendChild(head);

    var body = document.createElement("div");
    Object.assign(body.style, {
      padding: "12px 14px",
      display: "flex",
      flexDirection: "column",
      gap: "8px",
    });

    var triggers = (timeline && Array.isArray(timeline.triggers)) ? timeline.triggers : [];
    var df = (timeline && timeline.deepfake_analysis) || {};
    var dfStatus = String(df.status || "NOT RUN").toUpperCase();
    var dfVerdict = String(df.verdict || "UNKNOWN").toUpperCase();
    var scoreStr = (typeof df.deepfake_score === "number" && dfStatus === "COMPLETED")
      ? Math.round(df.deepfake_score * 100) + "%"
      : "—";

    var dfRow = document.createElement("div");
    dfRow.textContent = "Deepfake Forensics: " + dfVerdict + " (" + scoreStr + ")";
    dfRow.style.color = "#b7ffb0";
    dfRow.style.fontWeight = "600";
    body.appendChild(dfRow);

    if (!triggers.length) {
      var none = document.createElement("div");
      none.textContent = "No false or misleading claims flagged.";
      none.style.color = "#8f9d8e";
      body.appendChild(none);
    } else {
      triggers.forEach(function (t) {
        var card = document.createElement("div");
        Object.assign(card.style, {
          padding: "8px 10px",
          borderRadius: "8px",
          background: "#070b07",
          border: "1px solid rgba(57, 255, 20, 0.18)",
        });
        var tag = document.createElement("div");
        tag.textContent = "[" + String(t.verdict || "INFO") + "] " + (t.headline || "");
        tag.style.fontWeight = "700";
        tag.style.color = (t.verdict === "VERIFIED") ? "#39ff14" : "#ff6b6b";
        card.appendChild(tag);

        if (t.explanation) {
          var exp = document.createElement("div");
          exp.textContent = t.explanation;
          exp.style.color = "#e8efe6";
          exp.style.marginTop = "3px";
          card.appendChild(exp);
        }
        if (Array.isArray(t.sources) && t.sources.length && t.sources[0] && t.sources[0].url) {
          var srcLink = document.createElement("a");
          srcLink.href = t.sources[0].url;
          srcLink.target = "_blank";
          srcLink.rel = "noopener noreferrer";
          srcLink.textContent = "SOURCE OF TRUTH: " + (t.sources[0].title || t.sources[0].url);
          Object.assign(srcLink.style, {
            display: "inline-block",
            marginTop: "6px",
            padding: "5px 8px",
            borderRadius: "6px",
            background: "rgba(57, 255, 20, 0.14)",
            border: "1px solid rgba(57, 255, 20, 0.45)",
            color: "#39ff14",
            fontSize: "12.5px",
            fontWeight: "700",
            textDecoration: "none",
          });
          card.appendChild(srcLink);
        }
        body.appendChild(card);
      });
    }
    box.appendChild(body);
    document.body.appendChild(box);

    // Drag anywhere on screen (left, right, top, bottom)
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
    document.addEventListener("mousemove", function (e) {
      if (!dragging) return;
      var x = Math.max(8, Math.min(window.innerWidth - box.offsetWidth - 8, e.clientX - offsetX));
      var y = Math.max(8, Math.min(window.innerHeight - 48, e.clientY - offsetY));
      box.style.left = x + "px";
      box.style.top = y + "px";
    });
    document.addEventListener("mouseup", function () {
      dragging = false;
    });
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
    await refreshActiveTab();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
