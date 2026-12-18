/*
 * DoomFilter content script.
 *
 * - Finds the largest visible HTML5 <video> on YouTube, X/Twitter, or Instagram
 *   (including videos inside open shadow roots) and re-checks on SPA mutations.
 * - Passively captures on-page live captions with a hybrid debounce + window
 *   tracker (adapted from live-fact-checker) and exposes them to the popup as
 *   a fallback transcript when backend caption paths fail.
 * - Watches timeupdate; when playback enters a checkpoint window it pauses the
 *   video, renders a frosted-glass verdict card over the player, and reads the
 *   voice script with window.speechSynthesis.
 * - Each checkpoint fires once per playback; scrubbing backward before a
 *   checkpoint resets it so it can fire again.
 *
 * Uses DOM APIs only (no HTML-string sinks) so it also works on pages with Trusted Types.
 */
(function () {
  "use strict";

  var root = typeof globalThis !== "undefined" ? globalThis : window;
  if (root.__doomFilterContentLoaded) {
    return;
  }
  root.__doomFilterContentLoaded = true;

  var ext = root.browser || root.chrome;
  if (!ext || !ext.runtime || !ext.runtime.onMessage) {
    return;
  }

  var TRIGGER_WINDOW_SEC = 1.5;
  var BACKWARD_TIMEUPDATE_EPS = 0.75;
  var TRIGGER_TOLERANCE = 0.000001;
  var MIN_VIDEO_EDGE_PX = 80;
  var MIN_VIDEO_VISIBLE_PX = 48;
  var DISCOVERY_MIN_INTERVAL_MS = 600;
  var PERIODIC_DISCOVERY_MS = 2000;

  // Live-caption capture (hybrid debounce + window, adapted from live-fact-checker).
  var CAPTION_POLL_MS = 500;
  var CAPTION_STABLE_POLLS = 2;
  var CAPTION_MAX_WINDOW_WAIT_MS = 3500;
  var CAPTION_LIVE_FLUSH_MS = 4000;
  var CAPTION_MAX_SEGMENTS = 1000;
  var CAPTION_HISTORY_LIMIT = 20;
  var CAPTION_TEXT_SELECTORS = [
    ".ytp-caption-segment",
    ".captions-text span",
    ".caption-visual-line span",
    ".caption-window span",
    ".ytp-caption-window-container span",
    ".ytp-caption-window-rollup span",
    ".ytp-caption-window-bottom span",
    "#captions span"
  ];
  var CAPTION_CONTAINER_SELECTORS = [
    ".ytp-caption-window-container",
    ".caption-window",
    ".captions-text",
    "#captions"
  ];
  var CAPTION_UI_JUNK_PATTERNS = [
    /\b(auto-generated|automatically generated|generado automáticamente)\b/i,
    /\bclick to access.*settings\b/i,
    /\bsubtitles?\b.*\b(settings|language|on|off)\b/i,
    /\bcaptions?\b.*\b(settings|language|on|off)\b/i,
    /\blanguage\b.*\b(original|audio)\b/i
  ];

  var VERDICT_LABELS = {
    OUT_OF_CONTEXT: "OUT OF CONTEXT",
    FALSE: "CAP DETECTED",
    MISLEADING: "MISLEADING",
    VERIFIED: "VERIFIED"
  };

  var VERDICT_TO_STICKER = {
    OUT_OF_CONTEXT: "DOOM_CONTEXT",
    FALSE: "HULK_NO_CAP",
    MISLEADING: "TONY_DONT_LIE",
    VERIFIED: "VERIFIED_SHIELD"
  };

  var KNOWN_STICKERS = {
    TONY_DONT_LIE: true,
    HULK_NO_CAP: true,
    DOOM_CONTEXT: true,
    VERIFIED_SHIELD: true
  };

  var STICKER_FALLBACK_LABELS = {
    TONY_DONT_LIE: "DON'T LIE",
    HULK_NO_CAP: "NO MORE CAP",
    DOOM_CONTEXT: "OUT OF CONTEXT",
    VERIFIED_SHIELD: "FACTS CHECKED"
  };

  var STOP_PROPAGATION_EVENTS = [
    "click",
    "dblclick",
    "mousedown",
    "mouseup",
    "pointerdown",
    "pointerup",
    "touchstart",
    "touchend",
    "wheel",
    "keydown",
    "keyup",
    "keypress",
    "contextmenu"
  ];

  var state = {
    initialized: false,
    enabled: true,
    voiceMuted: false,
    timeline: null,
    triggers: [],
    triggeredIds: new Set(),
    pendingTriggers: [],
    pendingFireTimer: 0,
    markerTrack: null,
    markerTrackKind: null,
    armedLocationKey: null,
    video: null,
    boundVideoHandlers: null,
    lastTime: 0,
    seekOrigin: null,
    overlayHost: null,
    overlayCard: null,
    overlayTrigger: null,
    overlayMuteButton: null,
    overlayResumeButton: null,
    overlayRafId: 0,
    overlayKeydownAttached: false,
    overlayKeyupAttached: false,
    overlayKeyupTimer: 0,
    ignoreNextKeyup: false,
    markerTooltip: null,
    speechUtterance: null,
    discoveryTimer: 0,
    discoveryIntervalId: 0,
    lastDiscoveryAt: 0,
    navigationTimers: [],
    scanProgress: null,
    scanPillHost: null,
    scanPillEl: null,
    scanPillRafId: 0,
    scanPillHideTimer: 0,
    scanPillLastTextAt: 0,
    captionPollTimer: 0,
    captionPollEnabledUntil: 0,
    potReadyLocationKey: null,
    liveCaptionSegments: [],
    liveCaptionLocationKey: null,
    liveCaptionWindow: null,
    roiStudio: null,
    roiResultCard: null,
    checkpointRevealTimer: 0,
    checkpointFlipTimer: 0,
    edgeDockEl: null
  };

  // -------------------------------------------------------------------------
  // Small helpers
  // -------------------------------------------------------------------------

  function createEl(tagName, className, text) {
    var el = document.createElement(tagName);
    if (className) {
      el.className = className;
    }
    if (typeof text === "string") {
      el.textContent = text;
    }
    return el;
  }

  function cleanText(value, maxLength) {
    if (value === null || typeof value === "undefined") {
      return "";
    }
    var text = String(value).replace(/\s+/g, " ").trim();
    if (typeof maxLength === "number" && text.length > maxLength) {
      text = text.slice(0, maxLength).trim();
    }
    return text;
  }

  function safeHttpUrl(value) {
    if (typeof value !== "string") {
      return null;
    }
    var raw = value.trim();
    if (!raw) {
      return null;
    }
    try {
      var parsed = new URL(raw);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return null;
      }
      return parsed.href;
    } catch (error) {
      return null;
    }
  }

  function hostnameFor(url) {
    try {
      return new URL(url).hostname.replace(/^www\./i, "") || url;
    } catch (error) {
      return url;
    }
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

  function currentLocationKey() {
    try {
      var host = (window.location.hostname || "").toLowerCase();
      var path = (window.location.pathname || "/").replace(/\/+$/, "") || "/";

      if (host === "youtube.com" || host.endsWith(".youtube.com") || host === "youtu.be" || host.endsWith(".youtu.be")) {
        var videoId = null;
        try {
          videoId = new URLSearchParams(window.location.search).get("v");
        } catch (error) {
          videoId = null;
        }
        if (videoId) {
          return "yt:" + videoId;
        }
        var shortMatch = path.match(/^\/(?:shorts|live|embed)\/([^/]+)/);
        if (shortMatch) {
          return "yt:" + shortMatch[1];
        }
      }

      if (host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com")) {
        var statusMatch = path.match(/\/status(?:es)?\/([^/]+)/);
        if (statusMatch) {
          return "x:" + statusMatch[1];
        }
      }

      if (host === "instagram.com" || host.endsWith(".instagram.com") || host === "instagr.am" || host.endsWith(".instagr.am")) {
        var igMatch = path.match(/^\/(?:reel|reels|p|tv)\/([^/]+)/);
        if (igMatch) {
          return "ig:" + igMatch[1];
        }
      }

      var isXHost = host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com");
      var isIgHost = host === "instagram.com" || host.endsWith(".instagram.com") || host === "instagr.am" || host.endsWith(".instagr.am");
      if (isXHost || isIgHost) {
        // Feed pages: key checkpoints/studio lifetime to the resolved
        // permalink so scrolling to the next post disarms cleanly.
        var resolvedFeed = null;
        try { resolvedFeed = resolveActiveVideoPermalink(); } catch (error) { resolvedFeed = null; }
        if (resolvedFeed) {
          return (isXHost ? "xfeed:" : "igfeed:") + resolvedFeed;
        }
      }

      return "url:" + host + path;
    } catch (error) {
      return "url:unknown";
    }
  }

  // -------------------------------------------------------------------------
  // Speech synthesis
  // -------------------------------------------------------------------------

  function stopSpeech() {
    try {
      if (typeof window.speechSynthesis !== "undefined" && window.speechSynthesis) {
        window.speechSynthesis.cancel();
      }
    } catch (error) {
      /* ignore */
    }
    state.speechUtterance = null;
  }

  function speak(text) {
    if (!state.enabled || state.voiceMuted) {
      return;
    }
    var script = cleanText(text, 700);
    if (!script) {
      return;
    }
    if (typeof window.speechSynthesis === "undefined" || typeof window.SpeechSynthesisUtterance === "undefined") {
      return;
    }

    var synth = window.speechSynthesis;
    try {
      // Cancel any prior readout first.
      synth.cancel();
      var utterance = new window.SpeechSynthesisUtterance(script);
      utterance.lang = /[\u0900-\u097F]/.test(script) ? "hi-IN" : "en-US";
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      utterance.volume = 1.0;
      utterance.onend = function () {
        if (state.speechUtterance === utterance) {
          state.speechUtterance = null;
        }
      };
      utterance.onerror = function () {
        if (state.speechUtterance === utterance) {
          state.speechUtterance = null;
        }
      };
      state.speechUtterance = utterance;
      synth.speak(utterance);
      if (synth.paused) {
        try {
          synth.resume();
        } catch (error) {
          /* ignore */
        }
      }
    } catch (error) {
      state.speechUtterance = null;
    }
  }

  function updateMuteButtonLabel() {
    var button = state.overlayMuteButton;
    if (!button) {
      return;
    }
    button.textContent = state.voiceMuted ? "Unmute Voice" : "Mute Voice";
    button.setAttribute("aria-pressed", state.voiceMuted ? "true" : "false");
    button.title = state.voiceMuted
      ? "Voice readout is muted for future alerts"
      : "Stop speaking and mute future voice readouts";
  }

  function toggleVoiceMuted() {
    state.voiceMuted = !state.voiceMuted;
    if (state.voiceMuted) {
      stopSpeech();
    }
    updateMuteButtonLabel();
    if (ext.storage && ext.storage.local) {
      try {
        var result = ext.storage.local.set({ voiceMuted: state.voiceMuted });
        if (result && typeof result.catch === "function") {
          result.catch(function () {});
        }
      } catch (error) {
        /* The overlay still works for this checkpoint even if persistence fails. */
      }
    }
  }

  // -------------------------------------------------------------------------
  // Sticker rendering: bundled die-cut PNG first (assets/stickers/*.png via
  // chrome.runtime.getURL), inline SVG fallback via DOMParser, text last.
  // No HTML-string sinks anywhere. Replacing a PNG file with the same filename is a
  // zero-code-change art swap.
  // -------------------------------------------------------------------------

  // Strict per-verdict custom routing (sticker key -> custom PNG):
  // VERIFIED/AUTHENTIC -> verified_custom.png, FALSE/DEEPFAKE_DETECTED
  // -> no_cap_custom.png, MISLEADING/SUSPICIOUS -> misleading_custom.png,
  // OUT_OF_CONTEXT -> doom_real.png. Missing custom files fall back to
  // the bundled per-verdict PNG, then to the inline SVG sticker.
  function stickerStateForVerdict(verdict) {
    var v = String(verdict || "").toUpperCase();
    return v === "VERIFIED" || v === "AUTHENTIC" ? "VERIFIED" : "NOT_VERIFIED";
  }

  function stickerKeyForVerdict(verdict) {
    var v = String(verdict || "").toUpperCase();
    if (v === "VERIFIED" || v === "AUTHENTIC") return "VERIFIED_SHIELD";
    if (v === "FALSE" || v === "DEEPFAKE_DETECTED" || v === "VOICE_CLONE_DETECTED" || v === "AI_GENERATED") return "HULK_NO_CAP";
    if (v === "OUT_OF_CONTEXT") return "DOOM_CONTEXT";
    return "TONY_DONT_LIE";
  }

  function buildConditionalStickerNode(state, fallbackStickerKey) {
    var catalog = root.DoomFilterStickers;
    var customFile = null;
    try {
      if (catalog && catalog.customFiles && catalog.customFiles[fallbackStickerKey]) {
        customFile = catalog.customFiles[fallbackStickerKey];
      } else if (catalog && catalog.conditionalFiles) {
        customFile = catalog.conditionalFiles[state] || null;
      }
    } catch (error) {
      customFile = null;
    }
    var runtime = ext && ext.runtime;
    if (customFile && runtime && typeof runtime.getURL === "function") {
      var img = document.createElement("img");
      img.className = "doomfilter-sticker doomfilter-sticker-png";
      img.alt = state === "VERIFIED" ? "VERIFIED" : "NOT VERIFIED";
      img.src = runtime.getURL("assets/stickers/" + customFile);
      var fallbackTried = false;
      img.addEventListener("error", function () {
        if (!fallbackTried) {
          fallbackTried = true;
          try {
            var fallbackFile = catalog && typeof catalog.fileFor === "function"
              ? catalog.fileFor(fallbackStickerKey)
              : null;
            if (fallbackFile) {
              img.src = runtime.getURL("assets/stickers/" + fallbackFile);
              return;
            }
          } catch (error) {
            /* fall through to the SVG sticker */
          }
        }
        var fallbackNode = buildStickerSvgNode(fallbackStickerKey);
        if (img.parentNode) {
          img.parentNode.replaceChild(fallbackNode, img);
        }
      });
      return img;
    }
    return buildStickerNode(fallbackStickerKey);
  }

  function buildStickerNode(stickerKey) {
    var catalog = root.DoomFilterStickers;
    var pngFile = null;
    try {
      if (catalog && typeof catalog.fileFor === "function") {
        pngFile = catalog.fileFor(stickerKey);
      }
    } catch (error) {
      pngFile = null;
    }
    var runtime = ext && ext.runtime;
    if (pngFile && runtime && typeof runtime.getURL === "function") {
      var img = document.createElement("img");
      img.className = "doomfilter-sticker doomfilter-sticker-png";
      img.alt = STICKER_FALLBACK_LABELS[stickerKey] || "DOOMFILTER";
      img.src = runtime.getURL("assets/stickers/" + pngFile);
      img.addEventListener("error", function () {
        var fallbackNode = buildStickerSvgNode(stickerKey);
        if (img.parentNode) {
          img.parentNode.replaceChild(fallbackNode, img);
        }
      });
      return img;
    }
    return buildStickerSvgNode(stickerKey);
  }

  function buildStickerSvgNode(stickerKey) {
    var catalog = root.DoomFilterStickers;
    if (catalog && typeof catalog.get === "function") {
      var svgText = "";
      try {
        svgText = catalog.get(stickerKey);
      } catch (error) {
        svgText = "";
      }
      if (svgText) {
        try {
          var parsed = new DOMParser().parseFromString(svgText, "image/svg+xml");
          var svgRoot = parsed && parsed.documentElement;
          if (
            svgRoot &&
            svgRoot.nodeName.toLowerCase() !== "parsererror" &&
            parsed.getElementsByTagName("parsererror").length === 0
          ) {
            var imported = document.importNode(svgRoot, true);
            imported.classList.add("doomfilter-sticker");
            imported.setAttribute("focusable", "false");
            return imported;
          }
        } catch (error) {
          /* Fall through to the text fallback below. */
        }
      }
    }

    var fallback = document.createElement("div");
    fallback.className = "doomfilter-sticker-fallback";
    fallback.textContent = STICKER_FALLBACK_LABELS[stickerKey] || "DOOMFILTER";
    return fallback;
  }

  // -------------------------------------------------------------------------
  // Overlay positioning + lifecycle
  // -------------------------------------------------------------------------

  function getFullscreenElement() {
    return document.fullscreenElement || document.webkitFullscreenElement || null;
  }

  function getNormalMount() {
    return document.body || document.documentElement;
  }

  function exitFullscreenSafely() {
    var exit = document.exitFullscreen || document.webkitExitFullscreen;
    if (typeof exit !== "function") {
      return;
    }
    try {
      var result = exit.call(document);
      if (result && typeof result.catch === "function") {
        result.catch(function () {});
      }
    } catch (error) {
      /* ignore */
    }
  }

  function enforceFullscreenMountable() {
    // A raw <video> in fullscreen lives alone in the top layer and cannot render
    // child overlays. Leave native video-fullscreen so the verdict card is visible;
    // container fullscreen (YouTube/X/Instagram) is supported without leaving it.
    var fs = getFullscreenElement();
    if (fs && state.video && fs === state.video) {
      exitFullscreenSafely();
    }
  }

  function handleFullscreenChange() {
    var fs = getFullscreenElement();
    if (fs && fs === state.video) {
      exitFullscreenSafely();
      return;
    }
    rebuildMarkers();
    if (state.scanPillHost) {
      updateScanPillPosition();
    }
    if (!state.overlayHost) {
      return;
    }
    updateOverlayPosition();
  }

  function getPlayerContainer(video) {
    if (!video) {
      return null;
    }
    var fs = getFullscreenElement();
    if (fs && fs !== video) {
      return fs;
    }
    try {
      if (typeof video.closest === "function") {
        var known = video.closest("#movie_player") || video.closest(".html5-video-player");
        if (known) {
          return known;
        }
      }
    } catch (error) {
      /* fall through to the rect-matching ancestor search */
    }
    var rect = null;
    try { rect = video.getBoundingClientRect(); } catch (error) { return null; }
    var el = video.parentElement || null;
    var depth = 0;
    while (el && depth < 5) {
      try {
        var r = el.getBoundingClientRect();
        if (r.width >= rect.width * 0.98 && r.height >= rect.height * 0.98 &&
            Math.abs(r.left - rect.left) < 4 && Math.abs(r.top - rect.top) < 4) {
          return el;
        }
      } catch (error) {
        return null;
      }
      el = el.parentElement || null;
      depth += 1;
    }
    return null;
  }

  // Popover top-layer promotion for fullscreen: moving a node auto-closes
  // any open popover, so ensureHostPopover must run AFTER the host has been
  // appended into the fullscreen element (called from updateOverlayPosition
  // right after reparenting, and on every tick while in fullscreen).
  function popoverSupported(host) {
    return Boolean(
      host &&
      typeof host.showPopover === "function" &&
      typeof host.hidePopover === "function"
    );
  }

  function hostPopoverIsOpen(host) {
    try {
      return Boolean(host && typeof host.matches === "function" && host.matches(":popover-open"));
    } catch (error) {
      return false;
    }
  }

  function ensureHostPopover(host) {
    if (!popoverSupported(host)) {
      return false;
    }
    try {
      host.setAttribute("popover", "manual");
      if (!hostPopoverIsOpen(host)) {
        host.showPopover();
      }
      return true;
    } catch (error) {
      return false;
    }
  }

  function releaseHostPopover(host) {
    if (!host || typeof host.getAttribute !== "function" || !host.getAttribute("popover")) {
      return;
    }
    try {
      if (popoverSupported(host) && hostPopoverIsOpen(host)) {
        host.hidePopover();
      }
    } catch (error) {
      /* ignore */
    }
    try {
      host.removeAttribute("popover");
    } catch (error) {
      /* ignore */
    }
  }

  function updateOverlayPosition() {
    var host = state.overlayHost;
    if (!host) {
      return;
    }
    var video = state.video;
    if (!video || !video.isConnected) {
      closeOverlay({ resume: false, stopSpeech: true });
      return;
    }

    var fs = getFullscreenElement();
    var fsIsMount = Boolean(fs && fs !== video && fs.nodeType === 1 && typeof fs.appendChild === "function");
    var containerMountEl = null;
    if (!fsIsMount) {
      try { containerMountEl = getPlayerContainer(video); } catch (error) { containerMountEl = null; }
    }
    var containerIsMount = Boolean(containerMountEl && containerMountEl !== video && containerMountEl.nodeType === 1 && typeof containerMountEl.appendChild === "function");
    var mount = fsIsMount ? fs : containerIsMount ? containerMountEl : getNormalMount();
    if (!mount) {
      return;
    }
    if (host.parentNode !== mount) {
      try {
        mount.appendChild(host);
      } catch (error) {
        return;
      }
    }

    // Fullscreen promotion runs AFTER any reparenting above (moving the node
    // auto-closes popovers): re-open into the top layer inside fsEl so the
    // HUD renders above the fullscreen video and YouTube's controls.
    var popoverActive = false;
    if (fsIsMount) {
      host.classList.add("doomfilter-overlay-host--fullscreen");
      popoverActive = ensureHostPopover(host);
    } else {
      host.classList.remove("doomfilter-overlay-host--fullscreen");
      releaseHostPopover(host);
    }

    var rect = video.getBoundingClientRect();
    var width = 0;
    var height = 0;

    if (fsIsMount || containerIsMount) {
      // Inside a fullscreen/player container, absolute coordinates follow the container's
      // own coordinate system even if it is transformed. Fixed children of a
      // transformed fullscreen element would otherwise be offset.
      var mountRect = (fsIsMount ? fs : containerMountEl).getBoundingClientRect();
      var fx1 = Math.max(rect.left, mountRect.left);
      var fy1 = Math.max(rect.top, mountRect.top);
      var fx2 = Math.min(rect.right, mountRect.right);
      var fy2 = Math.min(rect.bottom, mountRect.bottom);
      width = Math.max(0, fx2 - fx1);
      height = Math.max(0, fy2 - fy1);
      if (width < 2 || height < 2) {
        host.style.visibility = "hidden";
        return;
      }
      if (popoverActive) {
        // Fullscreen CSS owns geometry (fixed inset-0 host); drop the
        // player-relative inline geometry so it cannot fight the stylesheet.
        try {
          if (typeof host.style.removeProperty === "function") {
            host.style.removeProperty("left");
            host.style.removeProperty("top");
            host.style.removeProperty("width");
            host.style.removeProperty("height");
          }
        } catch (error) {
          /* ignore */
        }
        host.style.visibility = "visible";
      } else {
        host.style.setProperty("position", "absolute", "important");
        host.style.setProperty("left", (fx1 - mountRect.left) + "px", "important");
        host.style.setProperty("top", (fy1 - mountRect.top) + "px", "important");
        host.style.setProperty("width", width + "px", "important");
        host.style.setProperty("height", height + "px", "important");
        host.style.visibility = "visible";
      }
    } else {
      var viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
      var viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
      var x1 = Math.max(0, rect.left);
      var y1 = Math.max(0, rect.top);
      var x2 = Math.min(viewportWidth, rect.right);
      var y2 = Math.min(viewportHeight, rect.bottom);
      width = Math.max(0, x2 - x1);
      height = Math.max(0, y2 - y1);
      if (width < 2 || height < 2) {
        host.style.visibility = "hidden";
        return;
      }
      host.style.setProperty("position", "fixed", "important");
      host.style.setProperty("left", x1 + "px", "important");
      host.style.setProperty("top", y1 + "px", "important");
      host.style.setProperty("width", width + "px", "important");
      host.style.setProperty("height", height + "px", "important");
      host.style.visibility = "visible";
    }

    host.classList.toggle("doomfilter-host-absolute", Boolean(fsIsMount || containerIsMount));
    host.classList.toggle("doomfilter-compact", width < 640 || height < 500);
    host.classList.toggle("doomfilter-narrow", width < 520);
  }

  function startOverlayLoop() {
    if (state.overlayRafId) {
      try {
        cancelAnimationFrame(state.overlayRafId);
      } catch (error) {
        /* ignore */
      }
      state.overlayRafId = 0;
    }
    var tick = function () {
      state.overlayRafId = 0;
      if (!state.overlayHost) {
        return;
      }
      updateOverlayPosition();
      if (!state.overlayHost) {
        return;
      }
      state.overlayRafId = window.requestAnimationFrame(tick);
    };
    state.overlayRafId = window.requestAnimationFrame(tick);
  }

  function closeOverlay(options) {
    var opts = options || {};
    var wasActive = Boolean(state.overlayTrigger);
    state.overlayTrigger = null;
    if (state.checkpointRevealTimer) {
      window.clearTimeout(state.checkpointRevealTimer);
      state.checkpointRevealTimer = 0;
    }
    if (state.checkpointFlipTimer) {
      window.clearTimeout(state.checkpointFlipTimer);
      state.checkpointFlipTimer = 0;
    }
    detachOverlayKeyboard();

    if (state.overlayRafId) {
      try {
        cancelAnimationFrame(state.overlayRafId);
      } catch (error) {
        /* ignore */
      }
      state.overlayRafId = 0;
    }
    if (state.overlayHost) {
      releaseHostPopover(state.overlayHost);
      try {
        state.overlayHost.remove();
      } catch (error) {
        /* ignore */
      }
    }
    state.overlayHost = null;
    state.overlayCard = null;
    state.overlayResumeButton = null;
    state.overlayMuteButton = null;
    refreshScanPillVisibility();

    if (opts.stopSpeech !== false) {
      stopSpeech();
    }

    if (opts.resume && wasActive) {
      var video = state.video;
      if (video && video.isConnected) {
        try {
          var result = video.play();
          if (result && typeof result.catch === "function") {
            result.catch(function () {});
          }
        } catch (error) {
          /* ignore */
        }
      }
    }

    // A same-window trigger queued behind the card we just dismissed fires
    // cleanly ~2s after Resume (see fireTrigger/fireNextPendingTrigger).
    if (opts.resume && state.pendingTriggers.length) {
      schedulePendingFire();
    }
  }

  function clearPendingTriggers() {
    state.pendingTriggers = [];
    if (state.pendingFireTimer) {
      window.clearTimeout(state.pendingFireTimer);
      state.pendingFireTimer = 0;
    }
  }

  function schedulePendingFire() {
    if (state.pendingFireTimer || !state.pendingTriggers.length) {
      return;
    }
    state.pendingFireTimer = window.setTimeout(function () {
      state.pendingFireTimer = 0;
      fireNextPendingTrigger();
    }, 2000);
  }

  function fireNextPendingTrigger() {
    if (!state.pendingTriggers.length || state.overlayTrigger || !state.enabled) {
      return;
    }
    var video = state.video;
    if (!video || !video.isConnected) {
      clearPendingTriggers();
      return;
    }
    var next = state.pendingTriggers[0];
    var now = Number(video.currentTime);
    // Playback was scrubbed far past the queued checkpoint while waiting:
    // drop it (scrubbing back before it re-arms it via the normal path).
    if (Number.isFinite(now) && now > next.trigger_sec + 30) {
      state.pendingTriggers.shift();
      if (state.pendingTriggers.length) {
        schedulePendingFire();
      }
      return;
    }
    state.pendingTriggers.shift();
    fireTrigger(next, video);
  }

  function resumeFromOverlay() {
    closeOverlay({ resume: true, stopSpeech: true });
  }

  // Space/Escape resume while the HUD is open. Capture phase + stopImmediate-
  // Propagation wins over YouTube's own space play/pause handler; the matching
  // keyup is swallowed right after resuming so the player cannot double-toggle.
  function isSpaceKey(event) {
    return Boolean(event) && (event.key === " " || event.key === "Spacebar");
  }

  function stopOverlayKey(event) {
    event.preventDefault();
    event.stopPropagation();
    if (typeof event.stopImmediatePropagation === "function") {
      event.stopImmediatePropagation();
    }
  }

  function isEditableKeyTarget(target) {
    if (!target) {
      return false;
    }
    var tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(target.isContentEditable);
  }

  function onOverlayKeydown(event) {
    if (!state.overlayTrigger || isEditableKeyTarget(event.target)) {
      return;
    }
    if (isSpaceKey(event)) {
      if (event.repeat) {
        stopOverlayKey(event);
        return;
      }
      stopOverlayKey(event);
      state.ignoreNextKeyup = true;
      resumeFromOverlay();
    } else if (event.key === "Escape") {
      stopOverlayKey(event);
      resumeFromOverlay();
    }
  }

  function onOverlayKeyup(event) {
    if (state.ignoreNextKeyup && isSpaceKey(event)) {
      state.ignoreNextKeyup = false;
      stopOverlayKey(event);
      detachOverlayKeyup();
    }
  }

  function attachOverlayKeyboard() {
    try {
      if (!state.overlayKeydownAttached && typeof document.addEventListener === "function") {
        document.addEventListener("keydown", onOverlayKeydown, true);
        state.overlayKeydownAttached = true;
      }
      if (!state.overlayKeyupAttached && typeof document.addEventListener === "function") {
        document.addEventListener("keyup", onOverlayKeyup, true);
        state.overlayKeyupAttached = true;
      }
    } catch (error) {
      /* Keyboard resume is a convenience; buttons still work without it. */
    }
  }

  function detachOverlayKeyup() {
    if (state.overlayKeyupAttached && typeof document.removeEventListener === "function") {
      try {
        document.removeEventListener("keyup", onOverlayKeyup, true);
      } catch (error) {
        /* ignore */
      }
    }
    state.overlayKeyupAttached = false;
    if (state.overlayKeyupTimer) {
      window.clearTimeout(state.overlayKeyupTimer);
      state.overlayKeyupTimer = 0;
    }
  }

  function detachOverlayKeyboard() {
    if (state.overlayKeydownAttached && typeof document.removeEventListener === "function") {
      try {
        document.removeEventListener("keydown", onOverlayKeydown, true);
      } catch (error) {
        /* ignore */
      }
    }
    state.overlayKeydownAttached = false;
    if (state.ignoreNextKeyup) {
      // Keep swallowing the pending Space keyup briefly so YouTube's handler
      // does not see it and re-pause right after we resumed playback.
      if (state.overlayKeyupTimer) {
        window.clearTimeout(state.overlayKeyupTimer);
      }
      state.overlayKeyupTimer = window.setTimeout(function () {
        state.ignoreNextKeyup = false;
        state.overlayKeyupTimer = 0;
        detachOverlayKeyup();
      }, 1000);
    } else {
      detachOverlayKeyup();
    }
  }

  // -------------------------------------------------------------------------
  // Live scan pill: subtle top-right on-video progress while a background
  // scan runs (normal + fullscreen, hidden while a checkpoint HUD is open).
  // -------------------------------------------------------------------------

  function scanPillStepMessage(scan) {
    var steps = scan && Array.isArray(scan.steps) ? scan.steps : [];
    var chosen = null;
    for (var i = steps.length - 1; i >= 0; i -= 1) {
      if (steps[i] && steps[i].status === "running") {
        chosen = steps[i];
        break;
      }
    }
    if (!chosen && steps.length) {
      chosen = steps[steps.length - 1];
    }
    var message = chosen ? String(chosen.message || "") : "";
    return message.replace(/^\u2713\s*/, "").trim();
  }

  function updateScanPillText() {
    if (!state.scanPillEl || !state.scanProgress) {
      return;
    }
    var scan = state.scanProgress;
    var message = scanPillStepMessage(scan) || "Scanning\u2026";
    var elapsed = 0;
    if (Number(scan.startedAt) > 0) {
      elapsed = Math.max(0, Math.floor((Date.now() - Number(scan.startedAt)) / 1000));
    }
    var armed = Number(scan.armed) || 0;
    var stamp = formatTime(elapsed);
    if (armed > 0) {
      stamp += " \u00B7 " + armed + " armed";
    }
    var next = "\u26A1 DOOMFILTER \u00B7 " + message + " (" + stamp + ")";
    if (state.scanPillEl.textContent !== next) {
      state.scanPillEl.textContent = next;
    }
  }

  function refreshScanPillVisibility() {
    if (!state.scanPillHost) {
      return;
    }
    var hudOpen = Boolean(state.overlayCard);
    state.scanPillHost.style.display = hudOpen ? "none" : "";
  }

  function removeScanPill() {
    if (state.scanPillHideTimer) {
      window.clearTimeout(state.scanPillHideTimer);
      state.scanPillHideTimer = 0;
    }
    if (state.scanPillRafId) {
      cancelAnimationFrame(state.scanPillRafId);
      state.scanPillRafId = 0;
    }
    if (state.scanPillHost) {
      releaseHostPopover(state.scanPillHost);
      try {
        state.scanPillHost.remove();
      } catch (error) {
        /* ignore */
      }
    }
    state.scanPillHost = null;
    state.scanPillEl = null;
    state.scanPillLastTextAt = 0;
  }

  function hideScanPillForHud() {
    if (state.scanPillHideTimer) {
      window.clearTimeout(state.scanPillHideTimer);
      state.scanPillHideTimer = 0;
    }
    // Force-hidden directly: at showOverlay entry the new card is not yet
    // assigned to state.overlayCard, so the visibility check would race.
    if (state.scanPillHost) {
      state.scanPillHost.style.display = "none";
    }
  }

  function updateScanPillPosition() {
    var host = state.scanPillHost;
    if (!host) {
      return;
    }
    var video = state.video;
    if (!video || !video.isConnected) {
      removeScanPill();
      return;
    }
    var fs = getFullscreenElement();
    var fsIsMount = Boolean(fs && fs !== video && fs.nodeType === 1 && typeof fs.appendChild === "function");
    var mount = fsIsMount ? fs : getNormalMount();
    if (!mount) {
      return;
    }
    if (host.parentNode !== mount) {
      try {
        mount.appendChild(host);
      } catch (error) {
        return;
      }
    }
    if (fsIsMount) {
      host.classList.add("doomfilter-scan-pill-host--fullscreen");
      ensureHostPopover(host);
      try {
        if (typeof host.style.removeProperty === "function") {
          host.style.removeProperty("left");
          host.style.removeProperty("top");
          host.style.removeProperty("width");
          host.style.removeProperty("height");
        }
      } catch (error) {
        /* ignore */
      }
      host.style.visibility = "visible";
      return;
    }
    host.classList.remove("doomfilter-scan-pill-host--fullscreen");
    releaseHostPopover(host);
    var rect = video.getBoundingClientRect();
    var viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
    var viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
    var x1 = Math.max(0, rect.left);
    var y1 = Math.max(0, rect.top);
    var x2 = Math.min(viewportWidth, rect.right);
    var y2 = Math.min(viewportHeight, rect.bottom);
    var width = Math.max(0, x2 - x1);
    var height = Math.max(0, y2 - y1);
    if (width < 2 || height < 2) {
      host.style.visibility = "hidden";
      return;
    }
    host.style.setProperty("position", "fixed", "important");
    host.style.setProperty("left", x1 + "px", "important");
    host.style.setProperty("top", y1 + "px", "important");
    host.style.setProperty("width", width + "px", "important");
    host.style.setProperty("height", height + "px", "important");
    host.style.visibility = "visible";
  }

  function startScanPillLoop() {
    if (state.scanPillRafId) {
      return;
    }
    var tick = function () {
      state.scanPillRafId = 0;
      if (!state.scanPillHost) {
        return;
      }
      updateScanPillPosition();
      if (!state.scanPillHost) {
        return;
      }
      var now = Date.now();
      if (now - state.scanPillLastTextAt >= 500) {
        state.scanPillLastTextAt = now;
        updateScanPillText();
        refreshScanPillVisibility();
      }
      state.scanPillRafId = window.requestAnimationFrame(tick);
    };
    state.scanPillRafId = window.requestAnimationFrame(tick);
  }

  function ensureScanPill() {
    if (state.scanPillHost) {
      return;
    }
    var host = document.createElement("div");
    host.className = "doomfilter-scan-pill-host";
    host.setAttribute("data-doomfilter", "scan-pill");
    host.setAttribute("role", "presentation");
    var pill = document.createElement("div");
    pill.className = "doomfilter-scan-pill doomfilter-scan-sticker";
    pill.setAttribute("aria-hidden", "true");
    var badgeImg = document.createElement("img");
    badgeImg.className = "doomfilter-scan-sticker-img";
    badgeImg.alt = "";
    try {
      badgeImg.src = ext.runtime.getURL("assets/stickers/doom_real.png");
    } catch (error) {
      badgeImg.src = "assets/stickers/doom_real.png";
    }
    badgeImg.addEventListener("error", function () {
      try {
        badgeImg.src = ext.runtime.getURL("assets/icon.svg");
      } catch (error) {
        badgeImg.src = "assets/icon.svg";
      }
    });
    pill.appendChild(badgeImg);
    var tip = document.createElement("span");
    tip.className = "doomfilter-scan-pill-tip";
    pill.appendChild(tip);
    host.appendChild(pill);
    state.scanPillHost = host;
    state.scanPillEl = tip;
    updateScanPillText();
    updateScanPillPosition();
    startScanPillLoop();
  }

  function handleScanProgress(scan) {
    if (!scan || typeof scan !== "object") {
      return;
    }
    if (scan.videoId && currentVideoId() && String(scan.videoId) !== currentVideoId()) {
      return;
    }
    state.scanProgress = scan;
    var status = String(scan.status || "");
    if (status === "running") {
      if (state.scanPillHideTimer) {
        window.clearTimeout(state.scanPillHideTimer);
        state.scanPillHideTimer = 0;
      }
      if (state.scanPillHost) {
        state.scanPillHost.classList.remove("is-fading");
      }
      ensureScanPill();
      updateScanPillText();
      refreshScanPillVisibility();
    } else if (status === "complete") {
      if (!state.scanPillHost) {
        return;
      }
      state.scanPillHost.classList.add("is-fading");
      if (state.scanPillHideTimer) {
        window.clearTimeout(state.scanPillHideTimer);
      }
      state.scanPillHideTimer = window.setTimeout(function () {
        state.scanPillHideTimer = 0;
        removeScanPill();
      }, 2500);
    } else if (status === "error" || status === "superseded") {
      removeScanPill();
    }
  }

  // -------------------------------------------------------------------------
  // Verdict lightning: jagged SVG bolts across the full video frame.
  // RED (danger) for FALSE/CAP/MISLEADING/OUT_OF_CONTEXT, GREEN (safe) for
  // VERIFIED. Built only with createElementNS (zero HTML-string sinks).
  // -------------------------------------------------------------------------

  function buildLightningSvg(container) {
    var svgNs = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(svgNs, "svg");
    svg.setAttribute("viewBox", "0 0 1280 720");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("class", "doomcheck-lightning-svg");
    svg.setAttribute("aria-hidden", "true");

    function addPath(d, kind) {
      ["glow", "core"].forEach(function (layer) {
        var path = document.createElementNS(svgNs, "path");
        path.setAttribute("d", d);
        path.setAttribute("fill", "none");
        path.setAttribute("stroke-linecap", "round");
        path.setAttribute("stroke-linejoin", "round");
        path.setAttribute("class", "df-bolt df-bolt-" + kind + " df-bolt-" + layer);
        svg.appendChild(path);
      });
    }

    var flash = document.createElementNS(svgNs, "rect");
    flash.setAttribute("x", "0");
    flash.setAttribute("y", "0");
    flash.setAttribute("width", "1280");
    flash.setAttribute("height", "720");
    flash.setAttribute("class", "df-bolt-flash");
    svg.appendChild(flash);

    addPath("M180 -20 L150 180 L230 210 L120 420 L190 450 L90 740", "main");
    addPath("M760 -20 L720 150 L800 180 L680 380 L750 410 L660 740", "main");
    addPath("M1120 -20 L1090 140 L1150 170 L1060 330 L1100 360 L1030 560", "main");
    addPath("M215 205 L95 300 L135 322", "branch");
    addPath("M760 180 L885 262 L852 302", "branch");
    container.appendChild(svg);
  }

  function showOverlay(trigger) {
    detachOverlayKeyboard();
    if (state.overlayHost) {
      if (state.overlayRafId) {
        cancelAnimationFrame(state.overlayRafId);
        state.overlayRafId = 0;
      }
      state.overlayHost.remove();
      state.overlayHost = null;
      state.overlayCard = null;
      state.overlayResumeButton = null;
      state.overlayMuteButton = null;
    }

    var host = document.createElement("div");
    host.className = "doomfilter-overlay-host";
    host.setAttribute("data-doomfilter", "overlay");
    host.setAttribute("role", "presentation");

    var theme = trigger.verdict === "VERIFIED" ? "verified" : "danger";
    // Tint inherited CSS accent vars (lightning FX below) from the host.
    // Clear any stale theme class first so VERIFIED <-> danger switches
    // always tint accurately.
    host.classList.remove("doomfilter-theme-danger", "doomfilter-theme-verified");
    host.classList.add("doomfilter-theme-" + theme);

    // Dramatic verdict-colored jagged SVG lightning behind the Corner HUD
    // card: RED for danger verdicts, GREEN for VERIFIED (1500ms, 3-flash).
    hideScanPillForHud();
    var fx = document.createElement("div");
    fx.className = "doomcheck-lightning-fx";
    fx.setAttribute("aria-hidden", "true");
    fx.setAttribute("data-lightning", theme === "verified" ? "safe" : "danger");
    buildLightningSvg(fx);
    host.appendChild(fx);
    window.setTimeout(function () {
      try { fx.remove(); } catch (error) { /* already detached */ }
    }, 1500);
    state.overlayHost = host;
    // Stop page-level hotkeys/click handlers from seeing events inside the overlay,
    // without preventDefault (links, focus and button activation must still work).
    STOP_PROPAGATION_EVENTS.forEach(function (eventName) {
      host.addEventListener(eventName, function (event) {
        if (eventName === "keydown" && event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          resumeFromOverlay();
          return;
        }
        event.stopPropagation();
      });
    });

    updateOverlayPosition();
    if (!state.overlayHost) {
      return;
    }
    startOverlayLoop();
    var reducedMotion = false;
    try {
      reducedMotion = Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    } catch (error) {
      reducedMotion = false;
    }
    if (reducedMotion) {
      finishOverlayCard(host, trigger);
      return;
    }
    playCheckpointReveal(host, trigger);
  }

  function finishOverlayCard(host, trigger) {
    var card = buildOverlayCardInto(host, trigger);
    var resumeButton = host.querySelector(".doomfilter-btn-resume");
    var muteButton = host.querySelector(".doomfilter-btn-ghost");
    state.overlayCard = card;
    state.overlayResumeButton = resumeButton;
    state.overlayMuteButton = muteButton;
    updateMuteButtonLabel();
    attachOverlayKeyboard();
    try {
      card.focus({ preventScroll: true });
    } catch (error) {
      try {
        card.focus();
      } catch (error2) {
        /* ignore */
      }
    }
  }

  function buildOverlayCardInto(host, trigger) {
    var theme = trigger.verdict === "VERIFIED" ? "verified" : "danger";
    var card = document.createElement("div");
    card.className = "doomfilter-card doomfilter-theme-" + theme;
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-modal", "false");
    var pillLabel = trigger.kind === "deepfake"
      ? "DEEPFAKE RISK"
      : (VERDICT_LABELS[trigger.verdict] || trigger.verdict);
    card.setAttribute("aria-label", "DoomFilter fact check: " + pillLabel);
    card.tabIndex = -1;

    // Pop-out die-cut PNG sticker overlapping the card's top-left corner.
    var stickerWrap = createEl("div", "doomfilter-sticker-wrap");
    stickerWrap.appendChild(buildConditionalStickerNode(stickerStateForVerdict(trigger.verdict), trigger.sticker));
    card.appendChild(stickerWrap);

    // Header strip: verdict pill + timestamp badge + dismiss.
    var top = createEl("div", "doomfilter-top");
    top.appendChild(createEl("span", "doomfilter-verdict-pill", pillLabel));
    if (trigger.badge_tag) {
      top.appendChild(createEl("span", "doomfilter-badge-tag", String(trigger.badge_tag)));
    }
    top.appendChild(createEl("span", "doomfilter-checkpoint", formatTime(trigger.trigger_sec)));
    var dismissButton = document.createElement("button");
    dismissButton.type = "button";
    dismissButton.className = "doomfilter-dismiss";
    dismissButton.textContent = "\u00d7";
    dismissButton.setAttribute("aria-label", "Dismiss and resume video");
    dismissButton.title = "Dismiss";
    dismissButton.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      resumeFromOverlay();
    });
    top.appendChild(dismissButton);
    card.appendChild(top);

    // Headline (one punchy line).
    card.appendChild(createEl("h2", "doomfilter-headline", trigger.headline || "Fact Check"));

    // Claim quote: compact italic with a thin left accent bar.
    if (trigger.claim) {
      var claimBox = createEl("div", "doomfilter-claim-box");
      claimBox.appendChild(createEl("p", "doomfilter-claim", "\u201C" + trigger.claim + "\u201D"));
      card.appendChild(claimBox);
    }

    // Explanation (1-2 razor-sharp sentences from the backend).
    if (trigger.explanation) {
      card.appendChild(createEl("p", "doomfilter-explanation", trigger.explanation));
    }

    // Deepfake / lip-sync forensics badge (only on forensics triggers).
    var hasDeepfakeTelemetry =
      trigger.kind === "deepfake" ||
      (trigger.deepfake_score !== null && typeof trigger.deepfake_score !== "undefined") ||
      Boolean(trigger.lip_sync_status);
    if (hasDeepfakeTelemetry) {
      var telemetry = createEl("div", "doomfilter-telemetry");
      var rawScore = trigger.deepfake_score;
      var scoreValue = rawScore === null || typeof rawScore === "undefined" ? NaN : Number(rawScore);
      var faceRisk = trigger.kind === "deepfake" || (Number.isFinite(scoreValue) && scoreValue >= 0.45);
      var faceText;
      if (Number.isFinite(scoreValue)) {
        var clampedScore = Math.max(0, Math.min(1, scoreValue));
        faceText = "FACE INTEGRITY " + String(Math.round(clampedScore * 100)) + "% \u2022 " + (faceRisk ? "DEEPFAKE RISK" : "REAL");
      } else {
        faceText = faceRisk ? "FACE INTEGRITY \u2022 DEEPFAKE RISK" : "FACE INTEGRITY \u2022 \u2014";
      }
      telemetry.appendChild(
        createEl("span", "doomfilter-telemetry-pill " + (faceRisk ? "doomfilter-telemetry-risk" : "doomfilter-telemetry-ok"), faceText)
      );

      var rawCorr = trigger.lip_sync_correlation;
      var corrText =
        rawCorr !== null && typeof rawCorr !== "undefined" && Number.isFinite(Number(rawCorr))
          ? " \u2022 " + Number(rawCorr).toFixed(2)
          : "";
      var lipText;
      var lipClass = "doomfilter-telemetry-neutral";
      if (trigger.lip_sync_status === "LIP_SYNC_MISMATCH") {
        lipText = "LIP-SYNC MISMATCH" + corrText;
        lipClass = "doomfilter-telemetry-risk";
      } else if (trigger.lip_sync_status === "SYNCED") {
        lipText = "LIP-SYNC SYNCED" + corrText;
        lipClass = "doomfilter-telemetry-ok";
      } else if (trigger.lip_sync_status === "NO_SPEECH") {
        lipText = "LIP-SYNC NO SPEECH";
      } else if (trigger.kind === "deepfake") {
        lipText = "LIP-SYNC UNKNOWN";
      }
      if (lipText) {
        telemetry.appendChild(createEl("span", "doomfilter-telemetry-pill " + lipClass, lipText));
      }
      card.appendChild(telemetry);
    }

    // Clickable live sources: compact pills (domain badge + short title), max 2.
    if (trigger.sources && trigger.sources.length) {
      var sourcesSection = createEl("div", "doomfilter-sources");
      var list = createEl("div", "doomfilter-source-list");
      trigger.sources.forEach(function (source) {
        if (list.childNodes.length >= 2) {
          return;
        }
        var url = safeHttpUrl(source && source.url);
        if (!url) {
          return;
        }
        var link = document.createElement("a");
        link.className = "doomfilter-source";
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.title = url;
        var domain = hostnameFor(url).replace(/^www\./, "").toUpperCase();
        link.appendChild(createEl("span", "doomfilter-source-domain", domain));
        link.appendChild(createEl("span", "doomfilter-source-title", cleanText(source.title, 140) || domain));
        list.appendChild(link);
      });
      if (list.childNodes.length > 0) {
        sourcesSection.appendChild(list);
        card.appendChild(sourcesSection);
      }
    }

    // Actions: Resume (+ Space hint) + Mute Voice toggle.
    var actions = createEl("div", "doomfilter-actions");

    var resumeButton = document.createElement("button");
    resumeButton.type = "button";
    resumeButton.className = "doomfilter-btn doomfilter-btn-resume";
    resumeButton.textContent = "Resume";
    var kbdHint = createEl("span", "doomfilter-kbd", "Space");
    kbdHint.setAttribute("aria-hidden", "true");
    resumeButton.appendChild(kbdHint);
    resumeButton.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      resumeFromOverlay();
    });

    var muteButton = document.createElement("button");
    muteButton.type = "button";
    muteButton.className = "doomfilter-btn doomfilter-btn-ghost";
    muteButton.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      toggleVoiceMuted();
    });

    actions.appendChild(resumeButton);
    actions.appendChild(muteButton);
    card.appendChild(actions);
    host.appendChild(card);
    return card;
  }

  // Cinematic checkpoint reveal: full-frame sticker takeover (1.8s hold)
  // -> FLIP to the top-right corner badge -> verdict card unfurls.
  // Click / Space / Escape skips instantly; reduced-motion goes straight
  // to the card in showOverlay.
  function playCheckpointReveal(host, trigger) {
    var wrap = document.createElement("div");
    wrap.className = "doomfilter-checkpoint-takeover";
    var stickerNode = buildConditionalStickerNode(stickerStateForVerdict(trigger.verdict), trigger.sticker);
    stickerNode.classList.add("doomfilter-checkpoint-sticker");
    wrap.appendChild(stickerNode);
    var caption = String(trigger.badge_tag || VERDICT_LABELS[trigger.verdict] || trigger.verdict || "");
    if (caption) {
      wrap.appendChild(createEl("div", "doomfilter-checkpoint-ribbon", caption));
    }
    host.appendChild(wrap);
    var finished = false;
    function clearRevealTimers() {
      if (state.checkpointRevealTimer) {
        window.clearTimeout(state.checkpointRevealTimer);
        state.checkpointRevealTimer = 0;
      }
      if (state.checkpointFlipTimer) {
        window.clearTimeout(state.checkpointFlipTimer);
        state.checkpointFlipTimer = 0;
      }
    }
    function removeSkipListeners() {
      host.removeEventListener("click", skipReveal);
      window.removeEventListener("keydown", skipRevealKey, true);
    }
    function finishReveal() {
      if (finished) {
        return;
      }
      finished = true;
      clearRevealTimers();
      removeSkipListeners();
      try { wrap.remove(); } catch (error) { /* ignore */ }
      if (!host.isConnected || state.overlayHost !== host) {
        return;
      }
      finishOverlayCard(host, trigger);
    }
    function skipReveal() {
      finishReveal();
    }
    function skipRevealKey(event) {
      if (event.key === " " || event.key === "Escape") {
        event.preventDefault();
        finishReveal();
      }
    }
    host.addEventListener("click", skipReveal);
    window.addEventListener("keydown", skipRevealKey, true);
    state.checkpointRevealTimer = window.setTimeout(function () {
      var badge = document.createElement("div");
      badge.className = "doomfilter-checkpoint-badge";
      badge.appendChild(buildConditionalStickerNode(stickerStateForVerdict(trigger.verdict), trigger.sticker));
      badge.style.visibility = "hidden";
      host.appendChild(badge);
      var fromRect = stickerNode.getBoundingClientRect();
      var toRect = badge.getBoundingClientRect();
      if (!fromRect.width || !toRect.width) {
        badge.style.visibility = "visible";
        finishReveal();
        return;
      }
      var dx = (toRect.left + toRect.width / 2) - (fromRect.left + fromRect.width / 2);
      var dy = (toRect.top + toRect.height / 2) - (fromRect.top + fromRect.height / 2);
      var scale = toRect.width / fromRect.width;
      stickerNode.style.transition = "transform 450ms cubic-bezier(0.22, 1, 0.36, 1)";
      window.requestAnimationFrame(function () {
        stickerNode.style.transform =
          "translate3d(" + dx + "px, " + dy + "px, 0) scale(" + scale + ")";
      });
      state.checkpointFlipTimer = window.setTimeout(function () {
        badge.style.visibility = "visible";
        finishReveal();
      }, 460);
    }, 1800);
  }


  // -------------------------------------------------------------------------
  // Live caption capture (hybrid debounce + window)
  //
  // Adapted from live-fact-checker: poll the caption DOM, require stability
  // for pre-recorded captions, but flush the longest accumulated text in a
  // window when live captions keep changing. Captured segments are only a
  // fallback transcript for the popup/backend; backend captions win first.
  // -------------------------------------------------------------------------

  function createLiveCaptionWindow() {
    return {
      lastRawText: "",
      stableCount: 0,
      longestText: "",
      startVideoTime: null,
      lastSeenVideoTime: null,
      startWallTime: 0,
      lastChangeWallTime: 0,
      flushed: false,
      lastSentText: "",
      sentHistory: []
    };
  }

  function ensureLiveCaptionWindow() {
    if (!state.liveCaptionWindow) {
      state.liveCaptionWindow = createLiveCaptionWindow();
    }
    return state.liveCaptionWindow;
  }

  function resetLiveCaptions(locationKey) {
    state.liveCaptionSegments = [];
    state.liveCaptionLocationKey = locationKey || currentLocationKey();
    state.liveCaptionWindow = createLiveCaptionWindow();
    state.potReadyLocationKey = null;
  }

  function currentVideoId() {
    try {
      var host = (window.location.hostname || "").toLowerCase();
      if (host === "youtube.com" || host.endsWith(".youtube.com") || host === "youtu.be" || host.endsWith(".youtu.be")) {
        var v = null;
        try {
          v = new URLSearchParams(window.location.search).get("v");
        } catch (error) {
          v = null;
        }
        if (v) {
          return v;
        }
        var m = /\/(?:shorts|live|embed)\/([^/]+)/.exec(window.location.pathname || "");
        return m ? m[1] : null;
      }
      if (host === "x.com" || host.endsWith(".x.com") || host === "twitter.com" || host.endsWith(".twitter.com")) {
        var xm = /\/status(?:es)?\/([^/]+)/.exec(window.location.pathname || "");
        return xm ? xm[1] : null;
      }
      if (host === "instagram.com" || host.endsWith(".instagram.com") || host === "instagr.am" || host.endsWith(".instagr.am")) {
        var im = /^\/(?:reel|reels|p|tv)\/([^/]+)/.exec(window.location.pathname || "");
        return im ? im[1] : null;
      }
    } catch (error) { /* ignore */ }
    return null;
  }

  function messageVideoIdMatches(message) {
    if (!message || !message.videoId) {
      return true;
    }
    var current = currentVideoId();
    return !current || String(message.videoId) === current;
  }

  function resetLiveCaptionAccumulation(keepRawText) {
    var previous = ensureLiveCaptionWindow();
    var fresh = createLiveCaptionWindow();
    fresh.lastSentText = previous.lastSentText;
    fresh.sentHistory = previous.sentHistory;
    fresh.lastRawText = typeof keepRawText === "string" ? keepRawText : "";
    state.liveCaptionWindow = fresh;
    return fresh;
  }

  function isCaptionUiJunk(text) {
    for (var i = 0; i < CAPTION_UI_JUNK_PATTERNS.length; i += 1) {
      if (CAPTION_UI_JUNK_PATTERNS[i].test(text)) {
        return true;
      }
    }
    return false;
  }

  function readLiveCaptionText() {
    var selectorIndex;
    var elements;
    var parts;
    var seen;
    var text;
    var i;
    var el;
    var t;

    for (selectorIndex = 0; selectorIndex < CAPTION_TEXT_SELECTORS.length; selectorIndex += 1) {
      try {
        elements = document.querySelectorAll(CAPTION_TEXT_SELECTORS[selectorIndex]);
      } catch (error) {
        continue;
      }
      if (!elements || !elements.length) {
        continue;
      }
      seen = new Set();
      parts = [];
      for (i = 0; i < elements.length; i += 1) {
        el = elements[i];
        if (el.closest && el.closest(".ytp-panel, .ytp-settings-menu, .ytp-menuitem, .ytp-popup")) {
          continue;
        }
        t = cleanText(el.textContent || "", 500);
        if (t && !seen.has(t) && !isCaptionUiJunk(t)) {
          seen.add(t);
          parts.push(t);
        }
      }
      text = parts.join(" ").trim();
      if (text && !isCaptionUiJunk(text)) {
        return text;
      }
    }

    for (selectorIndex = 0; selectorIndex < CAPTION_CONTAINER_SELECTORS.length; selectorIndex += 1) {
      var container = null;
      try {
        container = document.querySelector(CAPTION_CONTAINER_SELECTORS[selectorIndex]);
      } catch (error) {
        continue;
      }
      if (container) {
        text = cleanText(container.textContent || "", 1000);
        if (text && !isCaptionUiJunk(text)) {
          return text;
        }
      }
    }
    return "";
  }

  function normalizeCaptionForCompare(text) {
    return cleanText(text)
      .toLowerCase()
      .replace(/[^\w\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function extractNewCaptionText(settledText) {
    var win = ensureLiveCaptionWindow();
    var text = cleanText(settledText, 1000);
    if (!text) {
      return "";
    }
    if (!win.lastSentText) {
      return text;
    }
    if (text.indexOf(win.lastSentText) === 0) {
      return text.slice(win.lastSentText.length).trim();
    }

    var words = text.split(/\s+/).filter(Boolean);
    var oldWords = win.lastSentText.split(/\s+/).filter(Boolean);
    var overlap;
    var i;
    for (i = Math.min(words.length, oldWords.length); i >= 1; i -= 1) {
      if (oldWords.slice(-i).join(" ") === words.slice(0, i).join(" ")) {
        overlap = i;
        break;
      }
    }
    if (overlap) {
      return words.slice(overlap).join(" ");
    }

    var normNew = normalizeCaptionForCompare(text);
    for (i = 0; i < win.sentHistory.length; i += 1) {
      var prevWords = win.sentHistory[i].split(/\s+/).filter(Boolean);
      var found = 0;
      var j;
      for (j = Math.min(words.length, prevWords.length); j >= 2; j -= 1) {
        if (prevWords.slice(-j).join(" ") === words.slice(0, j).join(" ")) {
          found = j;
          break;
        }
      }
      if (found) {
        return words.slice(found).join(" ");
      }
      if (normNew && normalizeCaptionForCompare(win.sentHistory[i]).indexOf(normNew) !== -1) {
        return "";
      }
    }
    return text;
  }

  function appendLiveCaptionSegment(text, start, end) {
    var cleaned = cleanText(text, 1000);
    if (cleaned.length < 2) {
      return;
    }
    var startValue = Number(start);
    var endValue = Number(end);
    if (!Number.isFinite(startValue)) {
      startValue = 0;
    }
    if (!Number.isFinite(endValue) || endValue <= startValue) {
      endValue = startValue + 1;
    }
    state.liveCaptionSegments.push({
      start: Math.round(Math.max(0, startValue) * 1000) / 1000,
      end: Math.round(endValue * 1000) / 1000,
      text: cleaned
    });
    while (state.liveCaptionSegments.length > CAPTION_MAX_SEGMENTS) {
      state.liveCaptionSegments.shift();
    }
  }

  function flushLiveCaptionWindow(endVideoTime) {
    var win = ensureLiveCaptionWindow();
    if (!win.longestText || win.flushed) {
      return false;
    }
    var newText = extractNewCaptionText(win.longestText);
    win.flushed = true;
    if (newText) {
      appendLiveCaptionSegment(
        newText,
        win.startVideoTime,
        endVideoTime === null || typeof endVideoTime === "undefined" ? win.lastSeenVideoTime : endVideoTime
      );
    }
    win.lastSentText = win.longestText;
    win.sentHistory.push(win.longestText);
    while (win.sentHistory.length > CAPTION_HISTORY_LIMIT) {
      win.sentHistory.shift();
    }
    return true;
  }

  function beginLiveCaptionWindow(rawText, videoTime, wallTime) {
    var win = ensureLiveCaptionWindow();
    win.longestText = rawText;
    win.startVideoTime = videoTime;
    win.lastSeenVideoTime = videoTime;
    win.startWallTime = wallTime;
    win.lastChangeWallTime = wallTime;
    win.flushed = false;
    win.stableCount = 0;
    win.lastRawText = rawText;
    return win;
  }

  function captureLiveCaption() {
    try {
      var locationKey = currentLocationKey();
      if (locationKey !== state.liveCaptionLocationKey) {
        resetLiveCaptions(locationKey);
      }
      // Poll gating: stop entirely once pot-timedtext succeeded for this
      // video; otherwise only poll while captions are rendered or within
      // 30s of an explicit live-captions request from the popup.
      if (state.potReadyLocationKey === locationKey) {
        return;
      }
      if (Date.now() > (state.captionPollEnabledUntil || 0)) {
        var hasCaptionSurface = false;
        try {
          hasCaptionSurface = Boolean(document.querySelector(
            ".ytp-caption-window-container, .caption-window, .captions-text, #captions"
          ));
        } catch (surfaceError) {
          hasCaptionSurface = false;
        }
        if (!hasCaptionSurface) {
          return;
        }
      }

      var raw = readLiveCaptionText();
      var wallTime = Date.now();
      var win = ensureLiveCaptionWindow();

      if (!raw) {
        if (win.longestText && !win.flushed) {
          flushLiveCaptionWindow(win.lastSeenVideoTime);
        }
        resetLiveCaptionAccumulation("");
        return;
      }

      var video = state.video;
      if (!video || !video.isConnected) {
        video = findBestVideo();
        if (video && video !== state.video) {
          setActiveVideo(video);
        }
      }
      if (!video || !video.isConnected) {
        return;
      }

      var nowVideoTime = Number(video.currentTime);
      if (!Number.isFinite(nowVideoTime)) {
        nowVideoTime = Number(state.lastTime) || 0;
      }

      if (win.startVideoTime === null) {
        beginLiveCaptionWindow(raw, nowVideoTime, wallTime);
        return;
      }

      if (raw.length > win.longestText.length) {
        win.longestText = raw;
      }
      win.lastSeenVideoTime = nowVideoTime;

      if (raw === win.lastRawText) {
        win.stableCount += 1;
        if (win.stableCount >= CAPTION_STABLE_POLLS && !win.flushed) {
          flushLiveCaptionWindow(nowVideoTime);
          var flushedRaw = raw;
          resetLiveCaptionAccumulation(flushedRaw);
          ensureLiveCaptionWindow().flushed = true;
        }
        return;
      }

      win.stableCount = 0;
      win.lastRawText = raw;
      win.lastChangeWallTime = wallTime;

      if (!win.flushed && win.startWallTime && wallTime - win.startWallTime > CAPTION_MAX_WINDOW_WAIT_MS) {
        flushLiveCaptionWindow(nowVideoTime);
        resetLiveCaptionAccumulation(raw);
        beginLiveCaptionWindow(raw, nowVideoTime, wallTime);
      } else if (win.flushed && win.startWallTime && wallTime - win.startWallTime > CAPTION_LIVE_FLUSH_MS) {
        resetLiveCaptionAccumulation(raw);
        beginLiveCaptionWindow(raw, nowVideoTime, wallTime);
      }
    } catch (error) {
      /* Passive caption capture must never break playback or the overlay. */
    }
  }

  function getLiveCaptionSegments() {
    var locationKey = currentLocationKey();
    if (locationKey !== state.liveCaptionLocationKey) {
      resetLiveCaptions(locationKey);
    } else {
      captureLiveCaption();
    }

    var segments = state.liveCaptionSegments.slice();
    var win = ensureLiveCaptionWindow();
    if (win.longestText && !win.flushed) {
      var newText = extractNewCaptionText(win.longestText);
      if (newText && newText.length >= 2) {
        var startValue = win.startVideoTime === null ? 0 : Number(win.startVideoTime);
        var endValue = Number(win.lastSeenVideoTime);
        if (!Number.isFinite(endValue) || endValue <= startValue) {
          endValue = startValue + 1;
        }
        segments.push({ start: startValue, end: endValue, text: newText });
      }
    }
    return segments.map(function (segment) {
      return {
        start: Number(segment.start),
        end: Number(segment.end),
        text: cleanText(segment.text, 1000)
      };
    });
  }

  // -------------------------------------------------------------------------
  // Video discovery
  // -------------------------------------------------------------------------

  function collectVideos(scanRoot, found, depth) {
    if (!scanRoot || depth > 8) {
      return;
    }
    var all;
    try {
      all = scanRoot.querySelectorAll("*");
    } catch (error) {
      return;
    }
    for (var i = 0; i < all.length; i += 1) {
      var el = all[i];
      if (el.tagName === "VIDEO") {
        found.add(el);
      }
      if (el.shadowRoot) {
        collectVideos(el.shadowRoot, found, depth + 1);
      }
    }
  }

  function visibleAreaOf(video) {
    if (!video || !video.isConnected) {
      return 0;
    }
    var rect;
    try {
      rect = video.getBoundingClientRect();
    } catch (error) {
      return 0;
    }
    if (rect.width < MIN_VIDEO_EDGE_PX || rect.height < MIN_VIDEO_EDGE_PX) {
      return 0;
    }

    try {
      var style = window.getComputedStyle(video);
      if (style) {
        if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse") {
          return 0;
        }
        var opacity = parseFloat(style.opacity);
        if (Number.isFinite(opacity) && opacity <= 0.01) {
          return 0;
        }
      }
    } catch (error) {
      /* getComputedStyle can fail on detached/transitional nodes; rely on rect. */
    }

    var viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
    var viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
    if (viewportWidth <= 0 || viewportHeight <= 0) {
      return 0;
    }

    var x1 = Math.max(0, rect.left);
    var y1 = Math.max(0, rect.top);
    var x2 = Math.min(viewportWidth, rect.right);
    var y2 = Math.min(viewportHeight, rect.bottom);
    var width = x2 - x1;
    var height = y2 - y1;
    if (width < MIN_VIDEO_VISIBLE_PX || height < MIN_VIDEO_VISIBLE_PX) {
      return 0;
    }
    return width * height;
  }

  function findBestVideo() {
    var found = new Set();
    collectVideos(document, found, 0);

    var best = null;
    var bestScore = 0;
    found.forEach(function (video) {
      var area = visibleAreaOf(video);
      if (area <= 0) {
        return;
      }
      var score = area;
      // Largest visible wins; a currently playing video gets a nudge, and the
      // attached video gets slight hysteresis so minor layout shifts do not swap it.
      if (!video.paused && !video.ended && video.readyState >= 2) {
        score *= 1.3;
      }
      if (video === state.video) {
        score *= 1.04;
      }
      if (score > bestScore) {
        bestScore = score;
        best = video;
      }
    });
    return best;
  }

  // -------------------------------------------------------------------------
  // Checkpoint triggers + seek handling
  // -------------------------------------------------------------------------

  function handleBackwardJump(now) {
    // Reset every trigger at or after the new playback position so it can fire again.
    for (var i = 0; i < state.triggers.length; i += 1) {
      var trigger = state.triggers[i];
      if (trigger.trigger_sec > now) {
        state.triggeredIds.delete(trigger.id);
      }
    }

    // Queued same-window triggers ahead of the new position leave the queue
    // and re-arm naturally through maybeTrigger when playback reaches them.
    if (state.pendingTriggers.length) {
      state.pendingTriggers = state.pendingTriggers.filter(function (pending) {
        return pending.trigger_sec <= now;
      });
      if (!state.pendingTriggers.length && state.pendingFireTimer) {
        window.clearTimeout(state.pendingFireTimer);
        state.pendingFireTimer = 0;
      }
    }

    // If the open card belongs to a checkpoint that is now ahead of playback,
    // dismiss it without resuming; the user rewound on purpose.
    var active = state.overlayTrigger;
    if (active && active.trigger_sec > now) {
      closeOverlay({ resume: false, stopSpeech: true });
    }
  }

  function finishSeek() {
    var video = state.video;
    if (!video) {
      state.seekOrigin = null;
      return;
    }
    var origin = state.seekOrigin;
    state.seekOrigin = null;
    var now = Number(video.currentTime);
    if (!Number.isFinite(now)) {
      return;
    }
    if (origin !== null && Number.isFinite(origin) && now < origin - 0.05) {
      handleBackwardJump(now);
    }
    state.lastTime = now;
  }

  function handleVideoSeeking() {
    var video = state.video;
    if (!video) {
      return;
    }
    if (state.seekOrigin === null) {
      var origin = Number.isFinite(state.lastTime) ? state.lastTime : Number(video.currentTime);
      state.seekOrigin = Number.isFinite(origin) ? origin : 0;
    }
  }

  function handleVideoSeeked() {
    if (!state.video) {
      return;
    }
    finishSeek();
  }

  function handleEmptied() {
    state.seekOrigin = null;
    var video = state.video;
    var current = video ? Number(video.currentTime) : 0;
    state.lastTime = Number.isFinite(current) ? current : 0;
  }

  function handleVideoTimeUpdate() {
    var video = state.video;
    if (!video) {
      return;
    }
    var now = Number(video.currentTime);
    if (!Number.isFinite(now)) {
      return;
    }

    if (state.seekOrigin !== null) {
      if (video.seeking) {
        return;
      }
      finishSeek();
      return;
    }

    var previous = state.lastTime;
    if (Number.isFinite(previous) && now < previous - BACKWARD_TIMEUPDATE_EPS) {
      handleBackwardJump(now);
    }
    state.lastTime = now;
    maybeTrigger(now, video);
  }

  function handlePlayWhileOverlay() {
    // Keep playback paused while a verdict card is open. Resume Video clears
    // overlayTrigger before calling video.play(), so it is not blocked here.
    if (state.overlayTrigger && state.video) {
      try {
        state.video.pause();
      } catch (error) {
        /* ignore */
      }
    }
  }

  function maybeTrigger(now, video) {
    if (!state.enabled || state.overlayTrigger || !video || video.seeking) {
      return;
    }
    if (!state.triggers.length) {
      return;
    }
    for (var i = 0; i < state.triggers.length; i += 1) {
      var trigger = state.triggers[i];
      if (state.triggeredIds.has(trigger.id)) {
        continue;
      }
      // Same-window triggers queued behind an open card are deferred until
      // ~2s after Resume (fireNextPendingTrigger), not fired inline here.
      var isPending = state.pendingTriggers.some(function (pending) {
        return pending.id === trigger.id;
      });
      if (isPending) {
        continue;
      }
      if (now + TRIGGER_TOLERANCE < trigger.trigger_sec) {
        break;
      }
      if (now <= trigger.trigger_sec + TRIGGER_WINDOW_SEC + TRIGGER_TOLERANCE) {
        fireTrigger(trigger, video);
        return;
      }
      // Playback is already past this trigger's 1.5s window (for example after a
      // forward seek); leave it untriggered so rewinding before it still works.
    }
  }

  function fireTrigger(trigger, video, options) {
    var manual = Boolean(options && options.manual);
    if ((!state.enabled && !manual) || state.overlayTrigger || !video) {
      return;
    }
    state.triggeredIds.add(trigger.id);
    // Same-window checkpoints (e.g. a fact-check trigger plus the injected
    // deepfake trigger for the same sampled window): the highest-priority
    // one (triggers are sorted deepfake-first) fires now; the rest are
    // QUEUED, not marked fired, and fire ~2s after the user resumes.
    state.triggers.forEach(function (other) {
      if (
        other !== trigger &&
        !state.triggeredIds.has(other.id) &&
        Math.abs(other.trigger_sec - trigger.trigger_sec) <= TRIGGER_WINDOW_SEC
      ) {
        var alreadyPending = state.pendingTriggers.some(function (pending) {
          return pending.id === other.id;
        });
        if (!alreadyPending) {
          state.pendingTriggers.push(other);
        }
      }
    });

    // 1. Pause immediately.
    try {
      video.pause();
    } catch (error) {
      /* ignore */
    }

    // 2. Render the frosted-glass verdict card over the player.
    state.overlayTrigger = trigger;
    try {
      showOverlay(trigger);
    } catch (error) {
      if (root.console && typeof root.console.warn === "function") {
        root.console.warn("[DoomFilter] Could not render the overlay:", error);
      }
      closeOverlay({ resume: true, stopSpeech: true });
      return;
    }

    if (!state.overlayHost) {
      return;
    }

    // 3. Cancel prior speech and read the verdict aloud.
    speak(trigger.voice_script);

    // Native <video> fullscreen cannot host DOM children; make sure we are not stuck there.
    enforceFullscreenMountable();
  }

  // -------------------------------------------------------------------------
  // Video attachment
  // -------------------------------------------------------------------------

  function clearMarkers() {
    if (state.markerTooltip) {
      try { state.markerTooltip.remove(); } catch (error) { /* ignore */ }
      state.markerTooltip = null;
    }
    if (state.markerTrack) {
      try { state.markerTrack.remove(); } catch (error) { /* ignore */ }
      state.markerTrack = null;
      state.markerTrackKind = null;
    }
  }

  // One shared floating tooltip for all markers, appended to the marker
  // track's parent (never inside a .ytp-progress-bar button, where YouTube
  // clips overflow) and positioned from live rects on hover/focus.
  function ensureMarkerTooltip() {
    var track = state.markerTrack;
    if (!track || !track.parentNode) {
      return null;
    }
    if (state.markerTooltip && state.markerTooltip.isConnected && state.markerTooltip.parentNode === track.parentNode) {
      return state.markerTooltip;
    }
    var tip = document.createElement("div");
    tip.className = "doomfilter-marker-tooltip";
    tip.setAttribute("aria-hidden", "true");
    track.parentNode.appendChild(tip);
    state.markerTooltip = tip;
    return tip;
  }

  function showMarkerTooltip(marker, label) {
    try {
      var tip = ensureMarkerTooltip();
      if (!tip) {
        return;
      }
      tip.textContent = label;
      var rect = marker.getBoundingClientRect();
      var parent = tip.offsetParent || tip.parentNode;
      if (!rect || !parent || typeof parent.getBoundingClientRect !== "function") {
        return;
      }
      var parentRect = parent.getBoundingClientRect();
      var x = rect.left - parentRect.left + rect.width / 2;
      var y = rect.top - parentRect.top - 10;
      var maxX = Math.max(80, parentRect.width - 80);
      x = Math.min(Math.max(x, 60), maxX);
      tip.style.left = x + "px";
      tip.style.top = y + "px";
      tip.classList.add("doomfilter-marker-tooltip-visible");
    } catch (error) {
      /* Native title fallback remains available. */
    }
  }

  function hideMarkerTooltip() {
    if (state.markerTooltip) {
      state.markerTooltip.classList.remove("doomfilter-marker-tooltip-visible");
    }
  }

  function handleMarkersDirty() {
    rebuildMarkers();
  }

  function updateMarkersPosition() {
    var track = state.markerTrack;
    if (!track || state.markerTrackKind !== "strip") {
      return;
    }
    var video = state.video;
    if (!video || !video.isConnected) {
      return;
    }
    var rect = video.getBoundingClientRect();
    track.style.left = Math.max(0, rect.left) + "px";
    track.style.top = Math.max(0, rect.bottom - 16) + "px";
    track.style.width = Math.max(0, rect.width) + "px";
  }

  function rebuildMarkers() {
    clearMarkers();
    var video = state.video;
    if (!video || !video.isConnected || !state.triggers.length) {
      return;
    }
    var duration = Number(video.duration);
    if (!Number.isFinite(duration) || duration <= 0) {
      return;
    }
    var track = document.createElement("div");
    track.className = "doomfilter-marker-track";
    track.setAttribute("data-doomfilter", "marker-track");
    var ytBar = null;
    try {
      ytBar = document.querySelector(".ytp-progress-bar") || document.querySelector(".ytp-progress-container");
    } catch (error) {
      ytBar = null;
    }
    if (ytBar && ytBar.parentElement) {
      ytBar.parentElement.appendChild(track);
      state.markerTrackKind = "youtube";
    } else {
      var mount = null;
      try { mount = getPlayerContainer(video) || getNormalMount(); } catch (error) { mount = getNormalMount(); }
      if (!mount) {
        return;
      }
      try {
        mount.appendChild(track);
      } catch (error) {
        return;
      }
      track.classList.add("doomfilter-marker-strip");
      state.markerTrackKind = "strip";
    }
    state.markerTrack = track;
    state.triggers.forEach(function (trigger) {
      var marker = document.createElement("button");
      marker.type = "button";
      marker.className = "doomfilter-marker " +
        (trigger.verdict === "VERIFIED" ? "doomfilter-marker-verified" : "doomfilter-marker-risk");
      marker.style.left = ((Number(trigger.trigger_sec) / duration) * 100) + "%";
      var verdictLabel = trigger.kind === "deepfake"
        ? "DEEPFAKE RISK"
        : (VERDICT_LABELS[trigger.verdict] || trigger.verdict);
      var label = formatTime(trigger.trigger_sec) + " \u00b7 " +
        (trigger.badge_tag ? String(trigger.badge_tag) + " \u00b7 " : "") +
        verdictLabel +
        (trigger.headline ? " \u2014 " + trigger.headline : "");
      marker.title = label;
      marker.setAttribute("aria-label", label);
      marker.setAttribute("data-trigger-id", trigger.id);
      marker.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        openCheckpointFromMarker(trigger);
      });
      marker.addEventListener("mouseenter", function () {
        showMarkerTooltip(marker, label);
      });
      marker.addEventListener("mouseleave", hideMarkerTooltip);
      marker.addEventListener("focus", function () {
        showMarkerTooltip(marker, label);
      });
      marker.addEventListener("blur", hideMarkerTooltip);
      track.appendChild(marker);
    });
    updateMarkersPosition();
  }

  function openCheckpointFromMarker(trigger) {
    var video = state.video;
    if (!video || !video.isConnected) {
      return;
    }
    if (state.overlayTrigger) {
      closeOverlay({ resume: false, stopSpeech: true });
    }
    try {
      video.pause();
    } catch (error) { /* ignore */ }
    var seekTo = Math.max(0, Number(trigger.trigger_sec) - 0.3);
    try {
      video.currentTime = seekTo;
    } catch (error) { /* ignore */ }
    state.lastTime = seekTo;
    state.seekOrigin = null;
    fireTrigger(trigger, video, { manual: true });
  }

  function appendTriggers(rawTriggers) {
    var clean;
    try {
      clean = sanitizeTimeline({ triggers: Array.isArray(rawTriggers) ? rawTriggers : [] });
    } catch (error) {
      return { appended: 0, checkpoints: state.triggers.length };
    }
    if (!state.timeline) {
      state.timeline = { url: "", deepfake_status: "SKIPPED", deepfake_analysis: null, triggers: [] };
    }
    if (!state.armedLocationKey) {
      state.armedLocationKey = currentLocationKey();
    }
    var byId = {};
    state.triggers.forEach(function (existing) { byId[existing.id] = existing; });
    var appended = 0;
    clean.triggers.forEach(function (trigger) {
      if (!Object.prototype.hasOwnProperty.call(byId, trigger.id)) {
        appended += 1;
      }
      byId[trigger.id] = trigger;
      state.triggeredIds.delete(trigger.id);
    });
    var merged = Object.keys(byId).map(function (id) { return byId[id]; });
    merged.sort(function (left, right) {
      var diff = left.trigger_sec - right.trigger_sec;
      if (Math.abs(diff) > 0.000001) {
        return diff;
      }
      var leftRank = left.kind === "deepfake" ? 0 : 1;
      var rightRank = right.kind === "deepfake" ? 0 : 1;
      return leftRank - rightRank;
    });
    state.triggers = merged;
    state.timeline.triggers = merged;
    rebuildMarkers();
    return { appended: appended, checkpoints: merged.length };
  }

  function getVideoHandlers() {
    if (!state.boundVideoHandlers) {
      state.boundVideoHandlers = {
        timeupdate: handleVideoTimeUpdate,
        seeking: handleVideoSeeking,
        seeked: handleVideoSeeked,
        emptied: handleEmptied,
        play: handlePlayWhileOverlay,
        loadedmetadata: handleMarkersDirty,
        durationchange: handleMarkersDirty
      };
    }
    return state.boundVideoHandlers;
  }

  function attachVideo(video) {
    var handlers = getVideoHandlers();
    video.addEventListener("timeupdate", handlers.timeupdate);
    video.addEventListener("seeking", handlers.seeking);
    video.addEventListener("seeked", handlers.seeked);
    video.addEventListener("emptied", handlers.emptied);
    video.addEventListener("play", handlers.play);
    video.addEventListener("loadedmetadata", handlers.loadedmetadata);
    video.addEventListener("durationchange", handlers.durationchange);
  }

  function detachVideo(video) {
    if (!video || !state.boundVideoHandlers) {
      return;
    }
    var handlers = state.boundVideoHandlers;
    video.removeEventListener("timeupdate", handlers.timeupdate);
    video.removeEventListener("seeking", handlers.seeking);
    video.removeEventListener("seeked", handlers.seeked);
    video.removeEventListener("emptied", handlers.emptied);
    video.removeEventListener("play", handlers.play);
    video.removeEventListener("loadedmetadata", handlers.loadedmetadata);
    video.removeEventListener("durationchange", handlers.durationchange);
  }

  function setActiveVideo(video) {
    var next = video || null;
    if (state.video === next) {
      return;
    }

    detachVideo(state.video);
    clearPendingTriggers();
    if (state.overlayTrigger) {
      closeOverlay({ resume: false, stopSpeech: true });
    }

    state.video = next;
    state.seekOrigin = null;

    if (next) {
      attachVideo(next);
      rebuildMarkers();
      var current = Number(next.currentTime);
      state.lastTime = Number.isFinite(current) ? current : 0;
    } else {
      state.lastTime = 0;
    }
  }

  function disarmForNavigation() {
    state.timeline = null;
    state.triggers = [];
    state.triggeredIds.clear();
    clearPendingTriggers();
    clearMarkers();
    state.armedLocationKey = null;
    state.seekOrigin = null;
    state.scanProgress = null;
    removeScanPill();
    resetLiveCaptions(currentLocationKey());
    if (state.overlayTrigger) {
      closeOverlay({ resume: false, stopSpeech: true });
    }
  }

  function checkArmedLocationStillValid() {
    if (!state.timeline || !state.armedLocationKey) {
      return;
    }
    if (currentLocationKey() !== state.armedLocationKey) {
      // SPA navigation moved to another video; old checkpoints must never fire on it.
      disarmForNavigation();
    }
  }

  function edgeDockActivate() {
    if (state.overlayCard) {
      resumeFromOverlay();
      return;
    }
    openRoiStudio({}).catch(function () { /* studio open is best-effort from the dock */ });
  }

  function ensureEdgeDock() {
    if (state.edgeDockEl) {
      return;
    }
    var host = document.createElement("div");
    host.className = "doomfilter-edge-dock";
    host.setAttribute("data-doomfilter", "edge-dock");
    var tab = document.createElement("button");
    tab.type = "button";
    tab.className = "doomfilter-edge-tab";
    tab.setAttribute("aria-label", "DoomFilter: open deepfake picker or toggle verdict");
    var img = document.createElement("img");
    img.className = "doomfilter-edge-tab-img";
    img.alt = "";
    try {
      img.src = ext.runtime.getURL("assets/icon.svg");
    } catch (error) {
      img.src = "assets/icon.svg";
    }
    tab.appendChild(img);
    var tip = document.createElement("span");
    tip.className = "doomfilter-edge-tip";
    var navPlatform = typeof navigator !== "undefined" && navigator ? String(navigator.platform || "") : "";
    var navUserAgent = typeof navigator !== "undefined" && navigator ? String(navigator.userAgent || "") : "";
    var isMacPlatform = /Mac|iPhone|iPad|iPod/.test(navPlatform + " " + navUserAgent);
    tip.textContent = isMacPlatform ? "\u2318 J" : "Ctrl J";
    tab.appendChild(tip);
    tab.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      edgeDockActivate();
    });
    host.appendChild(tab);
    document.body.appendChild(host);
    state.edgeDockEl = host;
    window.setInterval(function () {
      if (!state.edgeDockEl) return;
      var fs = null;
      try { fs = getFullscreenElement(); } catch (error) { fs = null; }
      state.edgeDockEl.style.display = fs ? "none" : "";
    }, 1500);
  }

  function discoverVideo() {
    state.lastDiscoveryAt = Date.now();
    checkArmedLocationStillValid();
    ensureEdgeDock();

    // Never swap videos out from under a visible verdict card unless it detached.
    if (state.overlayTrigger && state.video && state.video.isConnected) {
      return state.video;
    }

    var best = findBestVideo();
    if (best !== state.video) {
      setActiveVideo(best);
    }
    return state.video;
  }

  function scheduleDiscovery(delayMs) {
    if (state.discoveryTimer) {
      return;
    }
    var wait = Math.max(0, Number(delayMs) || 0);
    var sinceLast = Date.now() - state.lastDiscoveryAt;
    if (sinceLast < DISCOVERY_MIN_INTERVAL_MS) {
      wait = Math.max(wait, DISCOVERY_MIN_INTERVAL_MS - sinceLast);
    }
    state.discoveryTimer = window.setTimeout(function () {
      state.discoveryTimer = 0;
      discoverVideo();
    }, wait);
  }

  function handleNavigationSignal() {
    stopOpenCvHud();
    checkArmedLocationStillValid();
    state.navigationTimers.forEach(function (timer) {
      clearTimeout(timer);
    });
    state.navigationTimers = [];
    state.navigationTimers.push(
      window.setTimeout(function () {
        discoverVideo();
      }, 90)
    );
    state.navigationTimers.push(
      window.setTimeout(function () {
        discoverVideo();
      }, 550)
    );
  }

  function handlePageHide() {
    if (state.overlayTrigger) {
      closeOverlay({ resume: false, stopSpeech: true });
    } else {
      stopSpeech();
    }
  }

  // -------------------------------------------------------------------------
  // Timeline sanitisation + arming
  // -------------------------------------------------------------------------

  function sanitizeTimeline(raw) {
    if (!raw || typeof raw !== "object" || !Array.isArray(raw.triggers)) {
      throw new Error("Timeline is missing a triggers array.");
    }

    var triggers = [];
    var seenIds = Object.create(null);

    raw.triggers.forEach(function (item, index) {
      if (!item || typeof item !== "object") {
        return;
      }
      var sec = Number(item.trigger_sec);
      if (!Number.isFinite(sec) || sec < 0) {
        return;
      }

      var verdict = typeof item.verdict === "string" ? item.verdict.toUpperCase() : "";
      if (!Object.prototype.hasOwnProperty.call(VERDICT_LABELS, verdict)) {
        verdict = "MISLEADING";
      }

      var sticker = typeof item.sticker === "string" && KNOWN_STICKERS[item.sticker]
        ? item.sticker
        : VERDICT_TO_STICKER[verdict];

      var id = typeof item.id === "string" && item.id.trim() ? item.id.trim() : "trigger_" + (index + 1);
      var baseId = id;
      var suffix = 1;
      while (seenIds[id]) {
        suffix += 1;
        id = baseId + "_" + suffix;
      }
      seenIds[id] = true;

      var sources = [];
      if (Array.isArray(item.sources)) {
        item.sources.forEach(function (source) {
          if (!source || typeof source !== "object" || sources.length >= 4) {
            return;
          }
          var url = safeHttpUrl(source.url);
          if (!url) {
            return;
          }
          sources.push({
            title: cleanText(source.title, 140) || hostnameFor(url),
            url: url
          });
        });
      }

      var kind = item.kind === "deepfake" ? "deepfake" : "factcheck";
      var rawDeepfakeScore = item.deepfake_score;
      var deepfakeScore =
        rawDeepfakeScore !== null && typeof rawDeepfakeScore !== "undefined" && Number.isFinite(Number(rawDeepfakeScore))
          ? Math.max(0, Math.min(1, Number(rawDeepfakeScore)))
          : null;
      var rawLipCorr = item.lip_sync_correlation;
      var lipSyncCorrelation =
        rawLipCorr !== null && typeof rawLipCorr !== "undefined" && Number.isFinite(Number(rawLipCorr))
          ? Math.max(-1, Math.min(1, Number(rawLipCorr)))
          : null;
      var rawLipStatus = cleanText(item.lip_sync_status, 40).toUpperCase();
      var lipSyncStatus = ["SYNCED", "LIP_SYNC_MISMATCH", "NO_SPEECH", "UNKNOWN", "NO_FACE_DETECTED"].indexOf(rawLipStatus) !== -1 ? rawLipStatus : null;

      triggers.push({
        id: id,
        trigger_sec: sec,
        verdict: verdict,
        sticker: sticker,
        headline: cleanText(item.headline, 90) || "Fact Check",
        claim: cleanText(item.claim, 500),
        explanation: cleanText(item.explanation, 1000),
        voice_script: cleanText(item.voice_script, 600),
        sources: sources,
        kind: kind,
        deepfake_score: deepfakeScore,
        lip_sync_status: lipSyncStatus,
        lip_sync_correlation: lipSyncCorrelation
      });
    });

    triggers.sort(function (left, right) {
      var diff = left.trigger_sec - right.trigger_sec;
      if (Math.abs(diff) > 0.000001) {
        return diff;
      }
      var leftRank = left.kind === "deepfake" ? 0 : 1;
      var rightRank = right.kind === "deepfake" ? 0 : 1;
      return leftRank - rightRank;
    });

    return {
      url: typeof raw.url === "string" ? raw.url : "",
      deepfake_status: typeof raw.deepfake_status === "string" ? raw.deepfake_status : "SKIPPED",
      deepfake_analysis: raw.deepfake_analysis && typeof raw.deepfake_analysis === "object" ? raw.deepfake_analysis : null,
      triggers: triggers
    };
  }

  // Rescan hygiene: wipe the previous timeline, markers, pending triggers
  // and any active HUD card before a fresh scan arms new checkpoints.
  function clearTimelineState() {
    if (state.overlayTrigger) {
      closeOverlay({ resume: false, stopSpeech: true });
    } else {
      stopSpeech();
    }
    stopOpenCvHud();
    state.timeline = null;
    state.triggers = [];
    if (state.triggeredIds && typeof state.triggeredIds.clear === "function") {
      state.triggeredIds.clear();
    }
    clearPendingTriggers();
    state.seekOrigin = null;
    state.armedLocationKey = null;
    rebuildMarkers();
  }

  function armTimeline(raw) {
    var clean = sanitizeTimeline(raw);

    if (state.overlayTrigger) {
      closeOverlay({ resume: true, stopSpeech: true });
    } else {
      stopSpeech();
    }

    state.timeline = clean;
    state.triggers = clean.triggers;
    state.triggeredIds.clear();
    clearPendingTriggers();
    state.seekOrigin = null;
    state.armedLocationKey = currentLocationKey();

    var best = findBestVideo();
    if (best !== state.video) {
      setActiveVideo(best);
    } else if (best) {
      var current = Number(best.currentTime);
      state.lastTime = Number.isFinite(current) ? current : 0;
    } else if (state.video) {
      setActiveVideo(null);
    }

    rebuildMarkers();

    return {
      armed: true,
      checkpoints: clean.triggers.length,
      videoFound: Boolean(state.video && state.video.isConnected),
      firstTriggerSec: clean.triggers.length ? clean.triggers[0].trigger_sec : null
    };
  }

  // -------------------------------------------------------------------------
  // Settings + messaging
  // -------------------------------------------------------------------------

  function applyEnabledState(enabled) {
    state.enabled = Boolean(enabled);
    if (!state.enabled) {
      if (state.overlayTrigger) {
        // Toggle turned off while a verdict card is open: release the pause.
        resumeFromOverlay();
      }
      return;
    }
    var video = state.video;
    if (video && !video.paused && !video.seeking) {
      maybeTrigger(Number(video.currentTime), video);
    }
    if (!state.overlayTrigger && state.pendingTriggers.length) {
      schedulePendingFire();
    }
  }

  function loadSettings() {
    if (!ext.storage || !ext.storage.local) {
      return Promise.resolve();
    }
    try {
      return ext.storage.local
        .get({ autoPauseVoice: true, voiceMuted: false })
        .then(function (stored) {
          state.enabled = !stored || stored.autoPauseVoice !== false;
          state.voiceMuted = Boolean(stored && stored.voiceMuted === true);
          if (!state.enabled && state.overlayTrigger) {
            resumeFromOverlay();
          }
          updateMuteButtonLabel();
        })
        .catch(function () {
          /* Keep defaults (ON, unmuted). */
        });
    } catch (error) {
      return Promise.resolve();
    }
  }

  function bindStorageListener() {
    if (!ext.storage || !ext.storage.onChanged) {
      return;
    }
    ext.storage.onChanged.addListener(function (changes, areaName) {
      if (areaName !== "local" || !changes) {
        return;
      }
      if (Object.prototype.hasOwnProperty.call(changes, "autoPauseVoice")) {
        applyEnabledState(changes.autoPauseVoice.newValue !== false);
      }
      if (Object.prototype.hasOwnProperty.call(changes, "voiceMuted")) {
        state.voiceMuted = changes.voiceMuted.newValue === true;
        if (state.voiceMuted) {
          stopSpeech();
        }
        updateMuteButtonLabel();
      }
    });
  }

  // Browser frame capture for POST /analyze-deepfake (zero-403 path).
  // Grabs up to 6 JPEG frames from the active <video> on an offscreen
  // canvas. A tainted canvas (SecurityError) reports the video rect so
  // the popup can fall back to captureVisibleTab cropping.
  function sleepMs(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms); });
  }

  function platformForCurrentHost() {
    var host = String((window.location && window.location.hostname) || "").toLowerCase();
    if (host.indexOf("youtube.com") !== -1 || host.indexOf("youtu.be") !== -1) return "youtube";
    if (host.indexOf("x.com") !== -1 || host.indexOf("twitter.com") !== -1) return "x";
    if (host.indexOf("instagram.com") !== -1 || host.indexOf("instagr.am") !== -1) return "instagram";
    return "other";
  }

  function closestContainerWith(el, selector) {
    var node = el;
    for (var depth = 0; node && depth < 8; depth += 1, node = node.parentElement) {
      if (node.tagName && String(node.tagName).toLowerCase() === "article") {
        return node;
      }
      if (node.querySelector) {
        var found = null;
        try { found = node.querySelector(selector); } catch (error) { found = null; }
        if (found && depth > 0) {
          return node;
        }
      }
    }
    return el && el.closest ? el.closest("article") : null;
  }

  // Canonical permalink for the video currently on screen. Feed pages
  // (X home/profile/search, IG /reels/ scroll) resolve through the article
  // or reel container that wraps the picked <video> element.
  function resolveActiveVideoPermalink() {
    try {
      var host = String((window.location && window.location.hostname) || "").toLowerCase();
      var path = window.location.pathname || "/";
      if (host.indexOf("youtube.com") !== -1 || host.indexOf("youtu.be") !== -1) {
        var ytId = null;
        try { ytId = new URLSearchParams(window.location.search).get("v"); } catch (error) { ytId = null; }
        if (!ytId) {
          var ytParts = path.split("/").filter(Boolean);
          if (ytParts.length >= 2 && ["shorts", "live", "embed", "v"].indexOf(ytParts[0]) !== -1) {
            ytId = ytParts[1];
          } else if (ytParts.length >= 1 && host.indexOf("youtu.be") !== -1) {
            ytId = ytParts[0];
          }
        }
        return ytId ? "https://www.youtube.com/watch?v=" + ytId : null;
      }
      if (host.indexOf("x.com") !== -1 || host.indexOf("twitter.com") !== -1) {
        var statusParts = path.split("/").filter(Boolean);
        var statusIndex = statusParts.indexOf("status") !== -1 ? statusParts.indexOf("status") : statusParts.indexOf("statuses");
        if (statusIndex > 0 && statusParts[statusIndex + 1]) {
          return "https://x.com/" + statusParts[statusIndex - 1] + "/status/" + statusParts[statusIndex + 1];
        }
        if (statusIndex === 0 && statusParts[1]) {
          return "https://x.com/i/status/" + statusParts[1];
        }
        var video = pickCaptureVideo();
        var article = video ? closestContainerWith(video, 'a[href*="/status/"]') : null;
        if (article) {
          var links = article.querySelectorAll('a[href*="/status/"]');
          for (var i = 0; i < links.length; i += 1) {
            var href = links[i].href || "";
            if (href.indexOf("/analytics") !== -1 || href.indexOf("/photo/") !== -1) {
              continue;
            }
            var linkParts = [];
            try { linkParts = new URL(href).pathname.split("/").filter(Boolean); } catch (error) { linkParts = []; }
            var linkStatusIndex = linkParts.indexOf("status") !== -1 ? linkParts.indexOf("status") : linkParts.indexOf("statuses");
            if (linkStatusIndex > 0 && linkParts[linkStatusIndex + 1]) {
              return "https://x.com/" + linkParts[linkStatusIndex - 1] + "/status/" + linkParts[linkStatusIndex + 1];
            }
          }
        }
        return null;
      }
      if (host.indexOf("instagram.com") !== -1 || host.indexOf("instagr.am") !== -1) {
        var igParts = path.split("/").filter(Boolean);
        if (igParts.length >= 2 && ["reel", "reels", "p", "tv"].indexOf(igParts[0]) !== -1) {
          if (igParts[1] && igParts[1] !== "audio") {
            return "https://www.instagram.com/reel/" + igParts[1] + "/";
          }
          return window.location.href.split("#")[0];
        }
        var igVideo = pickCaptureVideo();
        var node = igVideo;
        for (var depth = 0; node && depth < 7; depth += 1, node = node.parentElement) {
          var link = null;
          try { link = node.querySelector ? node.querySelector('a[href*="/reel/"], a[href*="/p/"], a[href*="/tv/"]') : null; } catch (error) { link = null; }
          if (link && link.href) {
            var linkPath = "";
            try { linkPath = new URL(link.href).pathname; } catch (error) { linkPath = ""; }
            var linkIgParts = linkPath.split("/").filter(Boolean);
            if (linkIgParts.length >= 2 && ["reel", "reels", "p", "tv"].indexOf(linkIgParts[0]) !== -1 && linkIgParts[1] && linkIgParts[1] !== "audio") {
              return "https://www.instagram.com/reel/" + linkIgParts[1] + "/";
            }
          }
        }
        return null;
      }
    } catch (error) {
      return null;
    }
    return null;
  }

  function scopedPageText(selectors, maxElements) {
    var chunks = [];
    try {
      for (var s = 0; s < selectors.length; s += 1) {
        var els = document.querySelectorAll(selectors[s]);
        var limit = Math.min(els.length, maxElements || 3);
        for (var i = 0; i < limit; i += 1) {
          var text = cleanText(els[i].textContent, 4000);
          if (text) chunks.push(text);
        }
        if (chunks.length) break;
      }
    } catch (error) {
      /* best-effort */
    }
    return chunks.join(" ").toLowerCase();
  }

  function detectPlatformAiDisclosure() {
    var result = { detected: false, label: null };
    try {
      var platform = platformForCurrentHost();
      var scopes = [];
      var phrases = [];
      if (platform === "youtube") {
        scopes = ["#meta-contents", "ytd-watch-metadata-block", "#above-the-fold", "#description-inner", "ytd-expandable-video-description-renderer"];
        phrases = ["altered or synthetic content", "significantly edited or digitally generated", "digitally generated"];
      } else if (platform === "instagram") {
        scopes = ["article header", "article", "header"];
        phrases = ["made with ai", "ai info"];
      } else if (platform === "x") {
        scopes = ["article"];
        phrases = ["manipulated media", "synthetic media", "ai-generated media", "ai-generated"]; 
      } else {
        return result;
      }
      var text = scopedPageText(scopes, 3);
      if (!text && platform === "x") {
        var video = pickCaptureVideo();
        var article = video ? closestContainerWith(video, "a") : null;
        if (article) text = cleanText(article.textContent, 4000).toLowerCase();
      }
      for (var i = 0; i < phrases.length; i += 1) {
        if (text.indexOf(phrases[i]) !== -1) {
          result = { detected: true, label: phrases[i] };
          break;
        }
      }
    } catch (error) {
      /* best-effort */
    }
    return result;
  }

  function collectTextTrackSegments() {
    var segments = [];
    try {
      var video = pickCaptureVideo();
      if (!video || !video.textTracks) {
        return segments;
      }
      for (var t = 0; t < video.textTracks.length; t += 1) {
        var track = video.textTracks[t];
        if (!track || (track.kind !== "captions" && track.kind !== "subtitles")) {
          continue;
        }
        var cues = track.cues;
        if (!cues || !cues.length) {
          continue;
        }
        var limit = Math.min(cues.length, 2000);
        for (var i = 0; i < limit; i += 1) {
          var cue = cues[i];
          var text = cleanText(cue && cue.text, 1000);
          if (!text) {
            continue;
          }
          var start = Number(cue.startTime) || 0;
          var prev = segments[segments.length - 1];
          if (prev && Math.abs(prev.start - start) < 0.001 && prev.text === text) {
            continue;
          }
          segments.push({ start: start, end: Number(cue.endTime) || start, text: text });
        }
        if (segments.length) {
          break;
        }
      }
    } catch (error) {
      return segments;
    }
    return segments;
  }

  function sendRuntimeMessage(message) {
    return new Promise(function (resolve) {
      try {
        var pending = ext.runtime.sendMessage(message);
        if (pending && typeof pending.then === "function") {
          pending.then(function (value) { resolve(value || null); }, function () { resolve(null); });
        } else {
          resolve(pending || null);
        }
      } catch (error) {
        resolve(null);
      }
    });
  }

  function seekVideoTo(video, targetSec, timeoutMs) {
    return new Promise(function (resolve) {
      if (!video || !Number.isFinite(Number(targetSec))) {
        resolve(false);
        return;
      }
      var target = Number(targetSec);
      if (Math.abs((Number(video.currentTime) || 0) - target) < 0.01 && video.readyState >= 2) {
        resolve(true);
        return;
      }
      var settled = false;
      var timer = window.setTimeout(function () {
        if (settled) return;
        settled = true;
        video.removeEventListener("seeked", onSeeked);
        resolve(false);
      }, Math.max(50, Number(timeoutMs) || 900));
      function onSeeked() {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        resolve(true);
      }
      video.addEventListener("seeked", onSeeked);
      try {
        video.currentTime = target;
      } catch (error) {
        window.clearTimeout(timer);
        video.removeEventListener("seeked", onSeeked);
        resolve(false);
      }
    });
  }

  function nextTwoFrames() {
    return new Promise(function (resolve) {
      var count = 0;
      var raf = typeof window.requestAnimationFrame === "function" ? window.requestAnimationFrame.bind(window) : null;
      if (!raf) {
        window.setTimeout(resolve, 32);
        return;
      }
      function step() {
        count += 1;
        if (count >= 2) {
          resolve();
        } else {
          raf(step);
        }
      }
      raf(step);
    });
  }

  function pickCaptureVideo() {
    // Largest *visible* (viewport-clipped) ready video wins — essential on
    // virtualised X/IG feeds with several stacked <video> elements. The
    // attached video keeps a small hysteresis nudge against layout shifts.
    var videos = document.querySelectorAll("video");
    var viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
    var viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
    var best = null;
    var bestArea = 0;
    videos.forEach(function (candidate) {
      if (!candidate || candidate.readyState < 2) {
        return;
      }
      var rect = candidate.getBoundingClientRect();
      if (rect.width < 180 || rect.height < 180) {
        return;
      }
      var visibleWidth = Math.max(0, Math.min(viewportWidth, rect.right) - Math.max(0, rect.left));
      var visibleHeight = Math.max(0, Math.min(viewportHeight, rect.bottom) - Math.max(0, rect.top));
      var area = visibleWidth * visibleHeight;
      if (candidate === state.video) {
        area *= 1.04;
      }
      if (area > bestArea) {
        bestArea = area;
        best = candidate;
      }
    });
    return best;
  }

  function extractPageAuthenticityMetadata() {
    var host = String((window.location && window.location.hostname) || "").toLowerCase();
    var platform = "other";
    var isVerified = false;
    var author = "";
    try {
      if (host.indexOf("youtube.com") !== -1 || host.indexOf("youtu.be") !== -1) {
        platform = "youtube";
        isVerified = Boolean(document.querySelector(
          "ytd-badge-supported-renderer .badge-style-type-verified, ytd-badge-supported-renderer [aria-label*='Verified'], #channel-name [aria-label*='Verified']"
        ));
        var ytAuthor = document.querySelector("#owner #channel-name a, ytd-video-owner-renderer #channel-name a");
        if (ytAuthor && ytAuthor.textContent) author = ytAuthor.textContent.trim().slice(0, 80);
      } else if (host.indexOf("x.com") !== -1 || host.indexOf("twitter.com") !== -1) {
        platform = "x";
        isVerified = Boolean(document.querySelector("[data-testid='icon-verified']"));
        var xAuthor = document.querySelector("[data-testid='User-Name'] span");
        if (xAuthor && xAuthor.textContent) author = xAuthor.textContent.trim().slice(0, 80);
      } else if (host.indexOf("instagram.com") !== -1 || host.indexOf("instagr.am") !== -1) {
        platform = "instagram";
        isVerified = Boolean(document.querySelector("svg[aria-label='Verified']"));
      }
    } catch (error) {
      /* metadata is best-effort; never break capture */
    }
    return {
      platform: platform,
      is_verified_account: isVerified,
      author_name: author,
      platform_ai_disclosure: detectPlatformAiDisclosure()
    };
  }

  // Range-seek capture (ROI studio + direct background launch): seeks to
  // evenly spaced timestamps in [startSec, endSec] with a 900ms per-seek
  // safety timeout, captures full frames (the backend applies crop_box
  // exactly once), and falls back to tab screenshots when the canvas is
  // CORS-tainted (common on X/Instagram media hosts). Without a range this
  // delegates to the proven playhead capture below.
  async function captureVideoFrames(message) {
    var startSec = message && message.startSec !== undefined && message.startSec !== null ? Number(message.startSec) : null;
    var endSec = message && message.endSec !== undefined && message.endSec !== null ? Number(message.endSec) : null;
    var hasRange = Number.isFinite(startSec) && Number.isFinite(endSec) && endSec > startSec;
    if (!hasRange) {
      return captureVideoFramesPlayhead(message || {});
    }
    var video = pickCaptureVideo();
    if (!video) {
      return { ok: false, error: "no-video" };
    }
    var roi = window.DoomFilterROI || null;
    var count = Math.max(1, Math.min(6, Number(message.count) || 6));
    var targets = roi && roi.evenlySpacedTimestamps
      ? roi.evenlySpacedTimestamps(startSec, endSec, count)
      : [startSec];
    var maxLongEdge = Math.max(480, Math.min(960, Number(message.maxWidth) || 960));
    var quality = Math.max(0.5, Math.min(0.85, Number(message.quality) || 0.85));
    var originalTime = Number(video.currentTime) || 0;
    var canvas = document.createElement("canvas");
    var context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) {
      return { ok: false, error: "canvas-unavailable" };
    }
    var frames = [];
    var timestamps = [];
    try {
      for (var i = 0; i < targets.length; i++) {
        await seekVideoTo(video, targets[i], 900);
        await nextTwoFrames();
        if (!(video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0)) {
          continue;
        }
        var scale = Math.min(1, maxLongEdge / Math.max(1, video.videoWidth, video.videoHeight));
        canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
        canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
        var dataUrl = null;
        try {
          context.drawImage(video, 0, 0, canvas.width, canvas.height);
          var pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
          var luminance = 0;
          var samples = 0;
          for (var p = 0; p < pixels.length; p += 64) {
            luminance += pixels[p] * 0.299 + pixels[p + 1] * 0.587 + pixels[p + 2] * 0.114;
            samples += 1;
          }
          if (samples > 0 && luminance / samples < 2) {
            continue;
          }
          var qualities = [quality, 0.7, 0.55];
          for (var qi = 0; qi < qualities.length; qi++) {
            dataUrl = canvas.toDataURL("image/jpeg", qualities[qi]);
            var approxBytes = Math.floor(dataUrl.length * 0.75);
            if (approxBytes <= 480000 || qi === qualities.length - 1) {
              break;
            }
          }
        } catch (error) {
          var rect = video.getBoundingClientRect();
          return {
            ok: false,
            tainted: true,
            video_rect: { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
            device_pixel_ratio: window.devicePixelRatio || 1,
            paused: Boolean(video.paused),
            current_time: targets[i],
            seek_targets: targets,
            page_metadata: extractPageAuthenticityMetadata()
          };
        }
        if (!dataUrl) {
          continue;
        }
        var comma = dataUrl.indexOf(",");
        frames.push(comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl);
        timestamps.push(targets[i]);
      }
    } finally {
      try {
        if (video.isConnected) {
          video.currentTime = originalTime;
        }
      } catch (error) { /* best-effort restore */ }
    }
    if (!frames.length) {
      return { ok: false, error: "no-frames", page_metadata: extractPageAuthenticityMetadata() };
    }
    return {
      ok: true,
      frames_base64: frames,
      timestamps_sec: timestamps,
      capture_source: "canvas",
      page_metadata: extractPageAuthenticityMetadata()
    };
  }

  // Tainted-canvas fallback that works with the popup closed: hide the ROI
  // studio, let Chrome paint (two rAFs), take up to 3 tab screenshots at
  // least 600ms apart (Chrome quota), and crop each to the rendered video
  // picture rect on a local canvas.
  async function captureFramesViaTabShots(video, taintInfo) {
    var frames = [];
    var timestamps = [];
    var hiddenHost = null;
    if (state.roiStudio && state.roiStudio.host) {
      hiddenHost = state.roiStudio.host;
      hiddenHost.style.visibility = "hidden";
    }
    try {
      await nextTwoFrames();
      var targets = (taintInfo && Array.isArray(taintInfo.seek_targets) && taintInfo.seek_targets.length)
        ? taintInfo.seek_targets.slice()
        : [Number(video.currentTime) || 0];
      if (targets.length > 3) {
        targets = [targets[0], targets[Math.floor(targets.length / 2)], targets[targets.length - 1]];
      }
      var roi = window.DoomFilterROI || null;
      for (var i = 0; i < targets.length; i++) {
        if (i > 0) {
          await sleepMs(600);
        }
        await seekVideoTo(video, targets[i], 900);
        await nextTwoFrames();
        var shot = await sendRuntimeMessage({ type: "DOOMFILTER_CAPTURE_TAB_SHOT" });
        if (!shot || !shot.ok || !shot.dataUrl) {
          continue;
        }
        var image = await loadImageFromDataUrl(shot.dataUrl);
        if (!image) {
          continue;
        }
        var rect = video.getBoundingClientRect();
        var fitted = String(getComputedStyle(video).objectFit || "contain");
        var elementRect = { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
        var rendered = roi && roi.computeRenderedVideoRect
          ? roi.computeRenderedVideoRect({ width: rect.width, height: rect.height }, video.videoWidth, video.videoHeight, fitted)
          : { x: 0, y: 0, width: rect.width, height: rect.height };
        var pictureRect = {
          left: rect.left + rendered.x,
          top: rect.top + rendered.y,
          width: rendered.width,
          height: rendered.height
        };
        var crop = roi && roi.computeScreenshotCrop
          ? roi.computeScreenshotCrop({
              rect: pictureRect,
              viewportWidth: window.innerWidth || document.documentElement.clientWidth || 1,
              viewportHeight: window.innerHeight || document.documentElement.clientHeight || 1,
              shotWidth: image.naturalWidth || image.width,
              shotHeight: image.naturalHeight || image.height
            })
          : null;
        if (!crop) {
          continue;
        }
        var maxLongEdge = 960;
        var scale = Math.min(1, maxLongEdge / Math.max(1, crop.width, crop.height));
        var canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(crop.width * scale));
        canvas.height = Math.max(1, Math.round(crop.height * scale));
        var context = canvas.getContext("2d", { willReadFrequently: true });
        if (!context) {
          continue;
        }
        context.drawImage(image, crop.x, crop.y, crop.width, crop.height, 0, 0, canvas.width, canvas.height);
        var dataUrl = null;
        var qualities = [0.82, 0.7, 0.55];
        for (var qi = 0; qi < qualities.length; qi++) {
          dataUrl = canvas.toDataURL("image/jpeg", qualities[qi]);
          if (Math.floor(dataUrl.length * 0.75) <= 480000 || qi === qualities.length - 1) {
            break;
          }
        }
        if (!dataUrl) {
          continue;
        }
        var comma = dataUrl.indexOf(",");
        frames.push(comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl);
        timestamps.push(Number(targets[i]) || 0);
        void elementRect;
      }
    } catch (error) {
      /* screenshot fallback is best-effort; empty frames fail honestly */
    } finally {
      if (hiddenHost) {
        hiddenHost.style.visibility = "";
      }
    }
    return { frames_base64: frames, timestamps_sec: timestamps };
  }

  function loadImageFromDataUrl(dataUrl) {
    return new Promise(function (resolve) {
      try {
        var image = new Image();
        image.onload = function () { resolve(image); };
        image.onerror = function () { resolve(null); };
        image.src = dataUrl;
      } catch (error) {
        resolve(null);
      }
    });
  }

  async function captureVideoFramesPlayhead(message) {
    var video = pickCaptureVideo();
    if (!video) {
      return { ok: false, error: "no-video" };
    }
    // Locked capture budget (must stay inside the popup race timeout and
    // the backend 500 KB/frame cap): 4 frames, 800 ms apart, <=960px long
    // edge, q0.85 with step-down re-encode, 2.4 s total deadline.
    var count = Math.max(1, Math.min(4, Number(message.count) || 4));
    var intervalMs = 800;
    var maxLongEdge = Math.max(480, Math.min(960, Number(message.maxWidth) || 960));
    var quality = Math.max(0.5, Math.min(0.85, Number(message.quality) || 0.85));
    var deadline = Date.now() + 2400;
    var paused = Boolean(video.paused || video.ended || !(video.duration > 0));
    var wanted = paused ? 1 : count;
    var frames = [];
    var timestamps = [];
    var lastTimestamp = null;
    var stallCount = 0;
    var canvas = document.createElement("canvas");
    var context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) {
      return { ok: false, error: "canvas-unavailable" };
    }
    for (var i = 0; i < wanted; i++) {
      if (i > 0) {
        if (Date.now() >= deadline) break;
        await sleepMs(Math.min(intervalMs, Math.max(0, deadline - Date.now())));
      }
      if (!(video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0)) {
        if (paused) break;
        continue;
      }
      var stamp = Number(video.currentTime) || 0;
      if (lastTimestamp !== null && Math.abs(stamp - lastTimestamp) < 0.001) {
        stallCount += 1;
        if (stallCount >= 2) break;
      } else {
        stallCount = 0;
      }
      lastTimestamp = stamp;
      var scale = Math.min(1, maxLongEdge / Math.max(1, video.videoWidth, video.videoHeight));
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
      var dataUrl = null;
      try {
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        // Black/poster-frame rejection: sample mean luminance (also throws
        // on a CORS-tainted canvas, sharing the taint fallback below).
        var pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
        var luminance = 0;
        var samples = 0;
        for (var p = 0; p < pixels.length; p += 64) {
          luminance += pixels[p] * 0.299 + pixels[p + 1] * 0.587 + pixels[p + 2] * 0.114;
          samples += 1;
        }
        if (samples > 0 && luminance / samples < 2) {
          if (paused) break;
          continue;
        }
        // Step quality down until the frame fits the backend 500 KB cap
        // (approx decoded bytes from base64 length) instead of being
        // silently dropped server-side.
        var qualities = [quality, 0.7, 0.55];
        for (var qi = 0; qi < qualities.length; qi++) {
          dataUrl = canvas.toDataURL("image/jpeg", qualities[qi]);
          var approxBytes = Math.floor(dataUrl.length * 0.75);
          if (approxBytes <= 480000 || qi === qualities.length - 1) {
            break;
          }
        }
      } catch (error) {
        var rect = video.getBoundingClientRect();
        return {
          ok: false,
          tainted: true,
          video_rect: { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
          device_pixel_ratio: window.devicePixelRatio || 1,
          paused: paused,
          current_time: stamp,
          page_metadata: extractPageAuthenticityMetadata()
        };
      }
      if (!dataUrl) {
        continue;
      }
      var comma = dataUrl.indexOf(",");
      frames.push(comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl);
      timestamps.push(stamp);
    }
    if (!frames.length) {
      return { ok: false, error: "no-frames", page_metadata: extractPageAuthenticityMetadata() };
    }
    return {
      ok: true,
      frames_base64: frames,
      timestamps_sec: timestamps,
      capture_source: "canvas",
      page_metadata: extractPageAuthenticityMetadata()
    };
  }

  // -----------------------------------------------------------------------
  // ROI selection studio: on-video crop box + dual-handle time-range
  // picker mounted in an overlay host locked to the <video> rect. All
  // geometry lives in roi_utils.js (rendered-picture space) so the
  // normalized crop aligns 1:1 with intrinsic frames and screenshots.
  // -----------------------------------------------------------------------

  var ROI_RISK_TAGS = {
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

  function positionHostToVideo(host, video) {
    if (!host || !video || !video.isConnected) {
      return false;
    }
    var fs = getFullscreenElement();
    var fsIsMount = Boolean(fs && fs !== video && fs.nodeType === 1 && typeof fs.appendChild === "function");
    var containerMount = null;
    if (!fsIsMount) {
      try { containerMount = getPlayerContainer(video); } catch (error) { containerMount = null; }
    }
    var containerIsMount = Boolean(containerMount && containerMount !== video && containerMount !== fs);
    var mount = fsIsMount ? fs : containerIsMount ? containerMount : getNormalMount();
    if (!mount) {
      return false;
    }
    if (host.parentNode !== mount) {
      try { mount.appendChild(host); } catch (error) { return false; }
    }
    var popoverActive = false;
    if (fsIsMount) {
      host.classList.add("doomfilter-overlay-host--fullscreen");
      popoverActive = ensureHostPopover(host);
    } else {
      host.classList.remove("doomfilter-overlay-host--fullscreen");
      releaseHostPopover(host);
    }
    var rect = video.getBoundingClientRect();
    if (fsIsMount || containerIsMount) {
      var mountRect = mount.getBoundingClientRect();
      var x1 = Math.max(rect.left, mountRect.left);
      var y1 = Math.max(rect.top, mountRect.top);
      var x2 = Math.min(rect.right, mountRect.right);
      var y2 = Math.min(rect.bottom, mountRect.bottom);
      var width = Math.max(0, x2 - x1);
      var height = Math.max(0, y2 - y1);
      if (width < 2 || height < 2) {
        host.style.visibility = "hidden";
        return false;
      }
      if (popoverActive) {
        try {
          if (typeof host.style.removeProperty === "function") {
            host.style.removeProperty("left");
            host.style.removeProperty("top");
            host.style.removeProperty("width");
            host.style.removeProperty("height");
          }
        } catch (error) { /* ignore */ }
      } else {
        host.style.setProperty("position", "absolute", "important");
        host.style.setProperty("left", (x1 - mountRect.left) + "px", "important");
        host.style.setProperty("top", (y1 - mountRect.top) + "px", "important");
        host.style.setProperty("width", width + "px", "important");
        host.style.setProperty("height", height + "px", "important");
      }
      host.style.visibility = "visible";
      return true;
    }
    var viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
    var viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
    var vx1 = Math.max(0, rect.left);
    var vy1 = Math.max(0, rect.top);
    var vx2 = Math.min(viewportWidth, rect.right);
    var vy2 = Math.min(viewportHeight, rect.bottom);
    if (vx2 - vx1 < 2 || vy2 - vy1 < 2) {
      host.style.visibility = "hidden";
      return false;
    }
    host.style.setProperty("position", "fixed", "important");
    host.style.setProperty("left", vx1 + "px", "important");
    host.style.setProperty("top", vy1 + "px", "important");
    host.style.setProperty("width", (vx2 - vx1) + "px", "important");
    host.style.setProperty("height", (vy2 - vy1) + "px", "important");
    host.style.visibility = "visible";
    return true;
  }

  function updateRoiBoxEl(st) {
    if (!st || !st.boxEl) return;
    var box = st.box || { x: 0, y: 0, w: 1, h: 1 };
    st.boxEl.style.left = (box.x * 100) + "%";
    st.boxEl.style.top = (box.y * 100) + "%";
    st.boxEl.style.width = (box.w * 100) + "%";
    st.boxEl.style.height = (box.h * 100) + "%";
    st.boxEl.style.display = st.fullFrame ? "none" : "";
  }

  function syncRoiToggles(st) {
    if (!st || !st.els) return;
    if (st.els.fullBtn) {
      st.els.fullBtn.setAttribute("aria-pressed", String(Boolean(st.fullFrame)));
      st.els.fullBtn.classList.toggle("is-on", Boolean(st.fullFrame));
    }
    if (st.els.audioBtn) {
      st.els.audioBtn.setAttribute("aria-pressed", String(Boolean(st.includeAudioLipsync)));
      st.els.audioBtn.classList.toggle("is-on", Boolean(st.includeAudioLipsync));
    }
    if (st.els.factcheckBtn) {
      st.els.factcheckBtn.setAttribute("aria-pressed", String(st.includeFactCheck !== false));
      st.els.factcheckBtn.classList.toggle("is-on", st.includeFactCheck !== false);
    }
    updateRoiBoxEl(st);
  }

  function updateRoiRangeUI(st) {
    if (!st || !st.els) return;
    var roi = window.DoomFilterROI || null;
    if (st.els.rangeWrap) st.els.rangeWrap.hidden = st.isLive;
    if (st.els.liveLabel) st.els.liveLabel.hidden = !st.isLive;
    if (st.els.startInput && !st.isLive) st.els.startInput.value = String(st.startSec);
    if (st.els.endInput && !st.isLive) st.els.endInput.value = String(st.endSec);
    if (st.els.badge) {
      st.els.badge.textContent = st.isLive
        ? "Current Moment (Live)"
        : roi && roi.formatRangeBadge
          ? roi.formatRangeBadge(st.startSec, st.endSec)
          : "";
    }
  }

  function positionRoiStudio() {
    var st = state.roiStudio;
    if (!st) return;
    var video = st.video;
    if (!video || !video.isConnected) {
      closeRoiStudio({ restore: false });
      return;
    }
    if (getFullscreenElement() === video) {
      closeRoiStudio({ restore: false });
      return;
    }
    if (currentLocationKey() !== st.locationKey) {
      closeRoiStudio({ restore: false });
      return;
    }
    if (!positionHostToVideo(st.host, video)) {
      return;
    }
    var roi = window.DoomFilterROI || null;
    var hostRect = st.host.getBoundingClientRect();
    var videoRect = video.getBoundingClientRect();
    var fit = "contain";
    try { fit = String(getComputedStyle(video).objectFit || "contain"); } catch (error) { fit = "contain"; }
    var rendered = roi && roi.computeRenderedVideoRect
      ? roi.computeRenderedVideoRect({ width: videoRect.width, height: videoRect.height }, video.videoWidth, video.videoHeight, fit)
      : { x: 0, y: 0, width: videoRect.width, height: videoRect.height };
    st.stage.style.left = (videoRect.left - hostRect.left + rendered.x) + "px";
    st.stage.style.top = (videoRect.top - hostRect.top + rendered.y) + "px";
    st.stage.style.width = Math.max(1, rendered.width) + "px";
    st.stage.style.height = Math.max(1, rendered.height) + "px";
  }

  function startRoiLoop() {
    var st = state.roiStudio;
    if (!st || st.rafId) return;
    var tick = function () {
      if (!state.roiStudio || state.roiStudio !== st) return;
      st.rafId = 0;
      positionRoiStudio();
      if (state.roiStudio === st) {
        st.rafId = window.requestAnimationFrame(tick);
      }
    };
    st.rafId = window.requestAnimationFrame(tick);
  }

  function closeRoiStudio(options) {
    var st = state.roiStudio;
    if (!st) return;
    state.roiStudio = null;
    if (st.rafId) {
      try { cancelAnimationFrame(st.rafId); } catch (error) { /* ignore */ }
      st.rafId = 0;
    }
    if (st.host) {
      releaseHostPopover(st.host);
      try { st.host.remove(); } catch (error) { /* ignore */ }
    }
    if (options && options.restore && st.video && st.video.isConnected && !st.wasPaused) {
      try {
        var played = st.video.play();
        if (played && typeof played.catch === "function") played.catch(function () {});
      } catch (error) { /* ignore */ }
    }
  }

  function bindRoiInteractions(st) {
    var host = st.host;
    var stage = st.stage;
    var boxEl = st.boxEl;
    var drag = null;
    function toNorm(event) {
      var rect = stage.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      return {
        x: (event.clientX - rect.left) / rect.width,
        y: (event.clientY - rect.top) / rect.height
      };
    }
    function applyBox(box) {
      var roi = window.DoomFilterROI || null;
      st.box = roi && roi.clampCropBox ? roi.clampCropBox(box) : box;
      updateRoiBoxEl(st);
    }
    boxEl.addEventListener("pointerdown", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var point = toNorm(event);
      if (!point) return;
      try { boxEl.setPointerCapture(event.pointerId); } catch (error) { /* ignore */ }
      var handle = event.target && event.target.dataset ? event.target.dataset.handle : null;
      drag = {
        mode: handle ? "resize" : "move",
        handle: handle,
        startPoint: point,
        startBox: Object.assign({}, st.box)
      };
    });
    stage.addEventListener("pointerdown", function (event) {
      if (event.target !== stage) return;
      event.preventDefault();
      event.stopPropagation();
      var point = toNorm(event);
      if (!point) return;
      try { stage.setPointerCapture(event.pointerId); } catch (error) { /* ignore */ }
      drag = { mode: "new", anchor: point };
      st.fullFrame = false;
      syncRoiToggles(st);
      applyBox({ x: point.x, y: point.y, w: 0.15, h: 0.15 });
    });
    function onMove(event) {
      if (!drag) return;
      var point = toNorm(event);
      if (!point) return;
      var dx = point.x - drag.startPoint.x;
      var dy = point.y - drag.startPoint.y;
      if (drag.mode === "move") {
        applyBox({
          x: drag.startBox.x + dx,
          y: drag.startBox.y + dy,
          w: drag.startBox.w,
          h: drag.startBox.h
        });
      } else if (drag.mode === "new") {
        applyBox({
          x: Math.min(drag.anchor.x, point.x),
          y: Math.min(drag.anchor.y, point.y),
          w: Math.abs(point.x - drag.anchor.x),
          h: Math.abs(point.y - drag.anchor.y)
        });
      } else if (drag.mode === "resize") {
        var box = Object.assign({}, drag.startBox);
        var right = drag.startBox.x + drag.startBox.w;
        var bottom = drag.startBox.y + drag.startBox.h;
        if (drag.handle && drag.handle.indexOf("w") !== -1) {
          box.x = drag.startBox.x + dx;
          box.w = right - box.x;
        }
        if (drag.handle && drag.handle.indexOf("e") !== -1) {
          box.w = drag.startBox.w + dx;
        }
        if (drag.handle && drag.handle.indexOf("n") !== -1) {
          box.y = drag.startBox.y + dy;
          box.h = bottom - box.y;
        }
        if (drag.handle && drag.handle.indexOf("s") !== -1) {
          box.h = drag.startBox.h + dy;
        }
        applyBox(box);
      }
    }
    function onUp() { drag = null; }
    stage.addEventListener("pointermove", onMove);
    boxEl.addEventListener("pointermove", onMove);
    stage.addEventListener("pointerup", onUp);
    boxEl.addEventListener("pointerup", onUp);
    stage.addEventListener("pointercancel", onUp);
    boxEl.addEventListener("pointercancel", onUp);
    ["pointerdown", "mousedown", "mouseup", "click", "dblclick", "touchstart", "touchend", "wheel", "contextmenu"].forEach(function (type) {
      host.addEventListener(type, function (event) { event.stopPropagation(); });
    });
    host.addEventListener("keydown", function (event) {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        closeRoiStudio({ restore: true });
        return;
      }
      event.stopPropagation();
    });
    host.addEventListener("keyup", function (event) { event.stopPropagation(); });
    function rangeHandler(which) {
      return function () {
        var roi = window.DoomFilterROI || null;
        if (!roi || st.isLive) return;
        var duration = Number(st.video.duration) || 0;
        var input = which === "start" ? st.els.startInput : st.els.endInput;
        var value = Number(input.value);
        if (!Number.isFinite(value)) return;
        var clamped = roi.clampRange(
          which === "start" ? value : st.startSec,
          which === "end" ? value : st.endSec,
          duration
        );
        if (!clamped) return;
        st.startSec = clamped.startSec;
        st.endSec = clamped.endSec;
        updateRoiRangeUI(st);
        try {
          st.video.currentTime = which === "start" ? st.startSec : st.endSec;
        } catch (error) { /* ignore */ }
      };
    }
    if (st.els.startInput) st.els.startInput.addEventListener("input", rangeHandler("start"));
    if (st.els.endInput) st.els.endInput.addEventListener("input", rangeHandler("end"));
    st.els.fullBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      st.fullFrame = !st.fullFrame;
      syncRoiToggles(st);
    });
    st.els.audioBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      st.includeAudioLipsync = !st.includeAudioLipsync;
      syncRoiToggles(st);
    });
    if (st.els.factcheckBtn) {
      st.els.factcheckBtn.addEventListener("click", function (event) {
        event.stopPropagation();
        st.includeFactCheck = !(st.includeFactCheck !== false);
        syncRoiToggles(st);
      });
    }
    st.els.cancelBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      closeRoiStudio({ restore: true });
    });
    st.els.analyzeBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      analyzeRoiSelection();
    });
  }

  // -----------------------------------------------------------------------
  // Scoped transcript harvest for cross-modal fact-check (2.5s budget):
  // sniffed bodies -> textTracks -> panel DOM -> live-caption buffer.
  // -----------------------------------------------------------------------

  function sliceTranscriptWindow(segments, lo, hi) {
    var out = [];
    var chars = 0;
    (segments || []).forEach(function (segment) {
      var start = Number(segment && segment.start);
      var end = Number(segment && segment.end);
      if (!Number.isFinite(start)) return;
      if (!Number.isFinite(end) || end <= start) end = start + 2;
      if (end < lo || start > hi) return;
      var text = String((segment && segment.text) || "").replace(/\s+/g, " ").trim();
      if (!text) return;
      if (out.length >= 60 || chars + text.length > 3500) return;
      chars += text.length;
      out.push({ start: start, end: end, text: text.slice(0, 500) });
    });
    return out;
  }

  function parsePanelTimestampText(text) {
    var m = /(\d+):(\d{2})(?::(\d{2}))?/.exec(String(text || ""));
    if (!m) return null;
    if (m[3] !== undefined) return Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
    return Number(m[1]) * 60 + Number(m[2]);
  }

  function parseTimedtextBodyMini(body) {
    var rows = [];
    try {
      var trimmed = String(body || "").trim();
      if (trimmed[0] === "{") {
        var data = JSON.parse(body);
        (data.events || []).forEach(function (event) {
          if (!event || !event.segs) return;
          var text = event.segs.map(function (seg) { return (seg && (seg.utf8 || seg.text)) || ""; }).join("");
          text = text.replace(/\s+/g, " ").trim();
          if (!text) return;
          var start = (Number(event.tStartMs) || 0) / 1000;
          var dur = (Number(event.dDurationMs) || 0) / 1000;
          rows.push({ start: start, end: dur > 0 ? start + dur : start + 2, text: text });
        });
      } else if (trimmed[0] === "<") {
        var pattern = /<p([^>]*)>([\s\S]*?)<\/p>/gi;
        var match;
        while ((match = pattern.exec(body)) !== null) {
          var tAttr = /t="([^"]*)"/.exec(match[1] || "");
          var dAttr = /d="([^"]*)"/.exec(match[1] || "");
          var rawT = tAttr ? parseFloat(tAttr[1]) : 0;
          var startSec = String(tAttr && tAttr[1]).indexOf(".") !== -1 ? rawT : rawT / 1000;
          var rawD = dAttr ? parseFloat(dAttr[1]) : 0;
          var durSec = String(dAttr && dAttr[1]).indexOf(".") !== -1 ? rawD : rawD / 1000;
          var cell = String(match[2] || "")
            .replace(/<[^>]+>/g, " ")
            .replace(/&quot;/g, '"')
            .replace(/&lt;/g, "<")
            .replace(/&gt;/g, ">")
            .replace(/&amp;/g, "&")
            .replace(/\s+/g, " ")
            .trim();
          if (cell) rows.push({ start: startSec, end: durSec > 0 ? startSec + durSec : startSec + 2, text: cell });
        }
      }
    } catch (error) {
      return [];
    }
    rows.sort(function (a, b) { return a.start - b.start; });
    return rows;
  }

  function extractTranscriptJsonSegmentsMini(data) {
    var out = [];
    function textOf(obj) {
      if (!obj || typeof obj !== "object") return "";
      var candidates = [obj.snippet, obj.text, obj.runs, obj.content];
      for (var c = 0; c < candidates.length; c += 1) {
        var cand = candidates[c];
        if (typeof cand === "string" && cand.trim()) return cand.replace(/\s+/g, " ").trim();
        if (Array.isArray(cand)) {
          var joined = cand.map(function (run) { return (run && (run.text || run.content)) || ""; }).join("");
          if (joined.trim()) return joined.replace(/\s+/g, " ").trim();
        } else if (cand && typeof cand === "object") {
          if (Array.isArray(cand.runs)) {
            var jr = cand.runs.map(function (run) { return (run && (run.text || run.content)) || ""; }).join("");
            if (jr.trim()) return jr.replace(/\s+/g, " ").trim();
          }
          if (typeof cand.content === "string" && cand.content.trim()) return cand.content.replace(/\s+/g, " ").trim();
        }
      }
      return "";
    }
    function walk(node, depth) {
      if (!node || typeof node !== "object" || depth > 24) return;
      var payloads = [];
      if (node.transcriptSegmentRenderer) payloads.push(node.transcriptSegmentRenderer);
      if (node.transcriptSegmentViewModel) payloads.push(node.transcriptSegmentViewModel);
      if (!payloads.length && Number.isFinite(Number(node.startMs)) && (node.snippet || node.text || node.runs)) {
        payloads.push(node);
      }
      payloads.forEach(function (payload) {
        var text = textOf(payload);
        var startMs = Number(payload.startMs);
        var start = Number.isFinite(startMs)
          ? startMs / 1000
          : parsePanelTimestampText(payload.timestampText || payload.startTimeText || payload.timestamp || "");
        if (!text || start === null || start === undefined || !Number.isFinite(Number(start))) return;
        var endMs = Number(payload.endMs);
        var seg = {
          start: Number(start),
          end: Number.isFinite(endMs) ? endMs / 1000 : Number(start) + 2,
          text: text
        };
        var duplicate = out.some(function (existing) { return existing.start === seg.start && existing.text === seg.text; });
        if (!duplicate) out.push(seg);
      });
      Object.keys(node).forEach(function (key) { walk(node[key], depth + 1); });
    }
    walk(data, 0);
    out.sort(function (a, b) { return a.start - b.start; });
    return out;
  }

  function parsePanelDomSegmentsMini() {
    var panel = null;
    try { panel = document.querySelector('[target-id*="transcript" i], ytd-transcript-renderer, macro-markers-panel-renderer'); } catch (error) { panel = null; }
    var rootNode = panel || document;
    var rows = rootNode.querySelectorAll("ytd-transcript-segment-renderer, transcript-segment-view-model");
    var out = [];
    for (var i = 0; i < rows.length; i += 1) {
      var row = rows[i];
      var tsEl = null;
      var textEl = null;
      try { tsEl = row.querySelector('.segment-timestamp, [class*="timestamp" i], .ytwTranscriptSegmentViewModelTimestamp'); } catch (error) { tsEl = null; }
      try { textEl = row.querySelector('.segment-text, span[role="text"], .yt-core-attributed-string, yt-formatted-string'); } catch (error) { textEl = null; }
      var start = parsePanelTimestampText(tsEl ? tsEl.textContent : "");
      var text = textEl ? String(textEl.textContent || "").replace(/\s+/g, " ").trim() : "";
      if (start !== null && text) {
        out.push({ start: start, end: null, text: text });
      }
    }
    if (out.length >= 3) {
      out.sort(function (a, b) { return a.start - b.start; });
      out.forEach(function (seg, idx) {
        var next = out[idx + 1];
        seg.end = next && next.start > seg.start ? next.start : seg.start + 4;
      });
      return out;
    }
    if (panel) {
      var lines = String(panel.innerText || "").split(/\n+/);
      var paired = [];
      var current = null;
      lines.forEach(function (line) {
        var raw = String(line || "").replace(/\s+/g, " ").trim();
        if (!raw) return;
        if (/^\d{1,2}:\d{2}(?::\d{2})?$/.test(raw)) {
          var onlyStart = parsePanelTimestampText(raw);
          if (onlyStart !== null) {
            if (current && current.text) paired.push(current);
            current = { start: onlyStart, end: null, text: "" };
          }
          return;
        }
        var inline = /^(\d{1,2}:\d{2}(?::\d{2})?)\s+(.+)$/.exec(raw);
        if (inline) {
          var inlineStart = parsePanelTimestampText(inline[1]);
          if (inlineStart !== null) {
            if (current && current.text) paired.push(current);
            current = { start: inlineStart, end: null, text: inline[2].trim() };
          }
          return;
        }
        if (current) current.text = current.text ? current.text + " " + raw : raw;
      });
      if (current && current.text) paired.push(current);
      paired.sort(function (a, b) { return a.start - b.start; });
      paired.forEach(function (seg, idx) {
        var next = paired[idx + 1];
        seg.end = next && next.start > seg.start ? next.start : seg.start + 4;
      });
      if (paired.length > out.length) return paired;
    }
    return out;
  }

  function currentYouTubeVideoIdMini() {
    try {
      var q = new URLSearchParams(window.location.search).get("v");
      if (q) return q;
      var parts = String(window.location.pathname || "").split("/").filter(Boolean);
      if (parts.length >= 2 && ["shorts", "live", "embed", "v"].indexOf(parts[0]) !== -1) return parts[1];
    } catch (error) { /* ignore */ }
    return null;
  }

  async function harvestScopedTranscript(range, video) {
    var deadline = Date.now() + 2500;
    var nowSec = Number(video && video.currentTime) || 0;
    var lo = range ? Math.max(0, range.startSec - 10) : Math.max(0, nowSec - 15);
    var hi = range ? range.endSec + 10 : nowSec + 15;
    function finish(segments, source) {
      var sliced = sliceTranscriptWindow(segments, lo, hi);
      return sliced.length ? { segments: sliced, source: source } : null;
    }
    try {
      var ytId = currentYouTubeVideoIdMini();
      if (ytId && window.__doomfilterPotBodies && window.__doomfilterPotBodies[ytId] && window.__doomfilterPotBodies[ytId].text) {
        var fromPot = finish(parseTimedtextBodyMini(window.__doomfilterPotBodies[ytId].text), "sniffer-timedtext");
        if (fromPot) return fromPot;
      }
      if (ytId && window.__doomfilterTranscriptBodies && window.__doomfilterTranscriptBodies[ytId] && window.__doomfilterTranscriptBodies[ytId].text) {
        try {
          var fromSniffed = finish(extractTranscriptJsonSegmentsMini(JSON.parse(window.__doomfilterTranscriptBodies[ytId].text)), "sniffer-get_transcript");
          if (fromSniffed) return fromSniffed;
        } catch (error) { /* fall through */ }
      }
      var fromTracks = finish(collectTextTrackSegments(), "browser_text_tracks");
      if (fromTracks) return fromTracks;
      var fromPanel = finish(parsePanelDomSegmentsMini(), "transcript-panel");
      if (fromPanel) return fromPanel;
      var fromLive = finish(getLiveCaptionSegments(), "live-dom");
      if (fromLive) return fromLive;
      if (ytId && Date.now() < deadline) {
        var opened = await new Promise(function (resolve) {
          var openedByUs = false;
          function closePanel() {
            try {
              var panelNow = document.querySelector('[target-id*="transcript" i], ytd-transcript-renderer');
              var closeBtn = panelNow ? panelNow.querySelector('#visibility-button button, button[aria-label*="Close" i]') : null;
              if (!closeBtn) closeBtn = document.querySelector('button[aria-label*="Close transcript" i]');
              if (closeBtn) closeBtn.click();
            } catch (error) { /* ignore */ }
          }
          function poll() {
            if (parsePanelDomSegmentsMini().length >= 3) {
              if (openedByUs) closePanel();
              resolve(true);
              return;
            }
            if (Date.now() >= deadline) {
              if (openedByUs) closePanel();
              resolve(false);
              return;
            }
            window.setTimeout(poll, 100);
          }
          try {
            var btn = document.querySelector("ytd-video-description-transcript-section-renderer button")
              || document.querySelector('button[aria-label*="transcript" i]');
            if (!btn) {
              var expand = document.querySelector("#description #expand, #expand");
              if (expand) {
                try { expand.click(); } catch (error) { /* ignore */ }
                window.setTimeout(function () {
                  try {
                    var lateBtn = document.querySelector("ytd-video-description-transcript-section-renderer button")
                      || document.querySelector('button[aria-label*="transcript" i]');
                    if (lateBtn) { lateBtn.click(); openedByUs = true; }
                    poll();
                  } catch (error) { resolve(false); }
                }, 300);
                return;
              }
              resolve(false);
              return;
            }
            btn.click();
            openedByUs = true;
            poll();
          } catch (error) {
            resolve(false);
          }
        });
        if (opened) {
          var fromOpenedPanel = finish(parsePanelDomSegmentsMini(), "transcript-panel");
          if (fromOpenedPanel) return fromOpenedPanel;
        }
      }
    } catch (error) {
      /* harvest is best-effort within budget */
    }
    return { segments: [], source: "none" };
  }

  async function openRoiStudio(options) {
    options = options || {};
    closeRoiStudio({ restore: true });
    var video = null;
    try { video = pickCaptureVideo(); } catch (error) { video = null; }
    if (!video && state.video && state.video.isConnected) {
      video = state.video;
    }
    if (!video || !video.isConnected) {
      return { ok: false, error: "no-video" };
    }
    var roi = window.DoomFilterROI || null;
    var duration = Number(video.duration);
    var isLive = !Number.isFinite(duration) || duration <= 0;
    var box = roi && roi.defaultCropBox ? roi.defaultCropBox() : { x: 0.16, y: 0.1, w: 0.68, h: 0.74 };
    var range = isLive ? null : roi && roi.defaultRange ? roi.defaultRange(video.currentTime, duration) : null;
    var wasPaused = Boolean(video.paused);
    var host = document.createElement("div");
    host.className = "doomfilter-overlay-host doomfilter-roi-host";
    host.setAttribute("data-doomfilter", "roi-studio");
    host.setAttribute("role", "dialog");
    host.setAttribute("aria-label", "DoomFilter deepfake selection studio");
    var stage = createEl("div", "doomfilter-roi-stage");
    stage.setAttribute("aria-label", "Drag to select the region to analyze");
    var boxEl = createEl("div", "doomfilter-roi-box");
    ["nw", "ne", "sw", "se"].forEach(function (name) {
      var handle = createEl("div", "doomfilter-roi-handle is-" + name);
      handle.dataset.handle = name;
      boxEl.appendChild(handle);
    });
    stage.appendChild(boxEl);
    host.appendChild(stage);
    var dock = createEl("div", "doomfilter-roi-dock");
    var liveLabel = createEl("span", "doomfilter-roi-live", "Current Moment (Live)");
    var rangeWrap = createEl("div", "doomfilter-roi-range");
    var startInput = document.createElement("input");
    startInput.type = "range";
    startInput.className = "doomfilter-roi-range-input is-start";
    startInput.min = "0";
    startInput.max = String(isLive ? 0 : duration);
    startInput.step = "0.1";
    startInput.setAttribute("aria-label", "Selection start");
    var endInput = document.createElement("input");
    endInput.type = "range";
    endInput.className = "doomfilter-roi-range-input is-end";
    endInput.min = "0";
    endInput.max = String(isLive ? 0 : duration);
    endInput.step = "0.1";
    endInput.setAttribute("aria-label", "Selection end");
    rangeWrap.appendChild(startInput);
    rangeWrap.appendChild(endInput);
    var badge = createEl("span", "doomfilter-roi-badge", "");
    var actions = createEl("div", "doomfilter-roi-actions");
    var fullBtn = document.createElement("button");
    fullBtn.type = "button";
    fullBtn.className = "doomfilter-roi-chip";
    fullBtn.textContent = "Full Frame";
    fullBtn.setAttribute("aria-pressed", "false");
    var factcheckBtn = document.createElement("button");
    factcheckBtn.type = "button";
    factcheckBtn.className = "doomfilter-roi-chip is-on";
    factcheckBtn.textContent = "+ Fact-Check";
    factcheckBtn.setAttribute("aria-pressed", "true");
    factcheckBtn.title = "Cross-check the spoken words in this window against live news sources";
    var audioBtn = document.createElement("button");
    audioBtn.type = "button";
    audioBtn.className = "doomfilter-roi-chip";
    audioBtn.textContent = "+ Audio/Lip-Sync";
    audioBtn.setAttribute("aria-pressed", "false");
    audioBtn.title = "Also run the targeted voice-clone + lip-sync check on the selected range";
    var analyzeBtn = document.createElement("button");
    analyzeBtn.type = "button";
    analyzeBtn.className = "doomfilter-roi-analyze";
    analyzeBtn.textContent = "\u26a1 Analyze Selection";
    var cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "doomfilter-roi-chip is-cancel";
    cancelBtn.textContent = "\u2715 Cancel";
    [fullBtn, factcheckBtn, audioBtn, analyzeBtn, cancelBtn].forEach(function (btn) { actions.appendChild(btn); });
    dock.appendChild(liveLabel);
    dock.appendChild(rangeWrap);
    dock.appendChild(badge);
    dock.appendChild(actions);
    host.appendChild(dock);
    var st = {
      host: host,
      stage: stage,
      boxEl: boxEl,
      video: video,
      box: box,
      fullFrame: false,
      includeFactCheck: true,
      includeAudioLipsync: false,
      isLive: isLive,
      startSec: range ? range.startSec : Number(video.currentTime) || 0,
      endSec: range ? range.endSec : Number(video.currentTime) || 0,
      wasPaused: wasPaused,
      locationKey: currentLocationKey(),
      url: typeof options.url === "string" ? options.url : null,
      apiKey: typeof options.apiKey === "string" ? options.apiKey : "",
      videoTitle: typeof options.video_title === "string" ? options.video_title : "",
      analyzing: false,
      rafId: 0,
      els: {
        liveLabel: liveLabel,
        rangeWrap: rangeWrap,
        startInput: startInput,
        endInput: endInput,
        badge: badge,
        fullBtn: fullBtn,
        factcheckBtn: factcheckBtn,
        audioBtn: audioBtn,
        analyzeBtn: analyzeBtn,
        cancelBtn: cancelBtn
      }
    };
    state.roiStudio = st;
    try { video.pause(); } catch (error) { /* ignore */ }
    bindRoiInteractions(st);
    updateRoiBoxEl(st);
    updateRoiRangeUI(st);
    positionRoiStudio();
    startRoiLoop();
    return { ok: true };
  }

  function showRoiResultCard(analysis, triggers) {
    if (state.opencvHud && !state.opencvHud.error) {
      state.opencvHud.pendingResultCard = { analysis: analysis, triggers: triggers };
      return;
    }
    if (state.roiResultCard) {
      state.roiResultCard.dispose();
    }
    var video = state.video && state.video.isConnected ? state.video : null;
    if (!video) {
      try { video = pickCaptureVideo(); } catch (error) { video = null; }
    }
    if (!video) return;
    var verdict = String((analysis && analysis.verdict) || "UNKNOWN").toUpperCase();
    var danger = verdict === "DEEPFAKE_DETECTED" || verdict === "SUSPICIOUS_MANIPULATION" ||
      verdict === "VOICE_CLONE_DETECTED" || verdict === "AI_GENERATED";
    var host = document.createElement("div");
    host.className = "doomfilter-overlay-host doomfilter-roi-result-host doomfilter-theme-" + (danger ? "danger" : "verified");
    host.setAttribute("data-doomfilter", "roi-result");
    var card = createEl("div", "doomfilter-roi-result-card");
    card.setAttribute("role", "status");
    var resultSticker = buildConditionalStickerNode(
      stickerStateForVerdict(verdict),
      stickerKeyForVerdict(verdict)
    );
    resultSticker.classList.add("doomfilter-roi-result-sticker");
    card.appendChild(resultSticker);
    var title = createEl("span", "doomfilter-roi-result-title", String((analysis && analysis.plain_verdict) || verdict.replace(/_/g, " ")));
    card.appendChild(title);
    var reasonText = String((analysis && (analysis.plain_reason || analysis.reason)) || "");
    if (reasonText) {
      card.appendChild(createEl("p", "doomfilter-roi-result-reason", reasonText));
    }
    var tags = analysis && Array.isArray(analysis.forensic_tags) ? analysis.forensic_tags : [];
    if (tags.length) {
      var tagRow = createEl("div", "doomfilter-roi-result-tags");
      tags.forEach(function (tag) {
        var pill = createEl("span", "doomfilter-forensic-tag" + (ROI_RISK_TAGS[String(tag)] ? " is-risk" : " is-context"), String(tag));
        tagRow.appendChild(pill);
      });
      card.appendChild(tagRow);
    }
    var trace = analysis && Array.isArray(analysis.model_trace) ? analysis.model_trace : [];
    if (trace.length) {
      var breakdown = createEl("div", "doomfilter-roi-result-breakdown");
      trace.forEach(function (entry) {
        var scoreText = entry && typeof entry.score === "number"
          ? Math.round(Math.max(0, Math.min(1, entry.score)) * 100) + "% "
          : "";
        var msText = entry && typeof entry.latency_ms === "number" && entry.latency_ms > 0
          ? " (" + entry.latency_ms + "ms)" : "";
        var line = createEl(
          "div",
          "doomfilter-roi-result-breakdown-line is-" + String((entry && entry.status) || "unknown"),
          String((entry && entry.model) || "Model") + ": " + scoreText +
            String((entry && entry.status) || "") +
            (entry && entry.detail ? " \u2014 " + String(entry.detail) : "") + msText
        );
        breakdown.appendChild(line);
      });
      card.appendChild(breakdown);
    }
    var semantic = analysis && analysis.semantic_check;
    if (semantic && (semantic.summary || (Array.isArray(semantic.sources) && semantic.sources.length))) {
      var semBox = createEl("div", "doomfilter-roi-result-semantic");
      semBox.appendChild(createEl("div", "doomfilter-roi-result-semantic-label", "FACT-CHECK CONTEXT"));
      if (semantic.summary) {
        semBox.appendChild(createEl("p", "doomfilter-roi-result-semantic-summary", String(semantic.summary)));
      }
      (Array.isArray(semantic.sources) ? semantic.sources : []).slice(0, 2).forEach(function (src) {
        var safeSrc = safeHttpUrl(src && src.url);
        if (!safeSrc) return;
        var link = document.createElement("a");
        link.href = safeSrc;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.className = "doomfilter-roi-result-semantic-link";
        link.textContent = String((src && src.title) || safeSrc).slice(0, 90);
        semBox.appendChild(link);
      });
      card.appendChild(semBox);
    }
    var closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "doomfilter-roi-result-close";
    closeBtn.textContent = "\u2715";
    closeBtn.setAttribute("aria-label", "Dismiss result");
    card.appendChild(closeBtn);
    var hudToggleBtn = document.createElement("button");
    hudToggleBtn.type = "button";
    hudToggleBtn.className = "doomfilter-roi-result-hud-toggle";
    hudToggleBtn.textContent = state.opencvHud ? "Stop Tracking" : "Show Tracking";
    hudToggleBtn.setAttribute("aria-label", "Toggle OpenCV face tracking");
    hudToggleBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      var active = toggleOpenCvHud(analysis || {});
      hudToggleBtn.textContent = active ? "Stop Tracking" : "Show Tracking";
    });
    card.appendChild(hudToggleBtn);
    host.appendChild(card);
    var disposed = false;
    var intervalId = 0;
    var dismissTimer = 0;
    function dispose() {
      if (disposed) return;
      disposed = true;
      if (intervalId) window.clearInterval(intervalId);
      if (dismissTimer) window.clearTimeout(dismissTimer);
      releaseHostPopover(host);
      try { host.remove(); } catch (error) { /* ignore */ }
      if (state.roiResultCard && state.roiResultCard.host === host) {
        state.roiResultCard = null;
      }
    }
    closeBtn.addEventListener("click", function (event) {
      event.stopPropagation();
      dispose();
    });
    state.roiResultCard = { host: host, dispose: dispose };
    positionHostToVideo(host, video);
    intervalId = window.setInterval(function () {
      if (!video.isConnected) {
        dispose();
        return;
      }
      positionHostToVideo(host, video);
    }, 300);
    dismissTimer = window.setTimeout(dispose, 14000);
    void triggers;
  }

  // -----------------------------------------------------------------------
  // DoomFilterOpenCvHud: REAL-TIME native OpenCV tracking overlay.
  // Frames are JPEG-captured from the live <video> and streamed via the
  // "doomfilter-opencv-track" port to background.js -> backend cv2 tracker.
  // ZERO FALLBACK: the box only ever comes from INIT_OK/BOX payloads; any
  // capture/init/frame failure renders an explicit crimson error banner.
  // DOM/Canvas only — no HTML-string sinks anywhere.
  // -----------------------------------------------------------------------

  var OPENCV_HUD_LERP_ALPHA = 0.28;
  var OPENCV_HUD_SEND_INTERVAL_MS = 55;
  var OPENCV_HUD_CROSS_ORIGIN_ERROR =
    "OPENCV TRACKING UNAVAILABLE \u2014 CROSS-ORIGIN VIDEO BLOCKED LIVE FRAME ACCESS";
  var OPENCV_HUD_MODEL_STEPS = {
    wvolf: true, siglip: true, raiw_fft: true, ffpp: true, v2: true,
    gend: true, provenance: true, factcheck: true, audio: true
  };

  function opencvHudReducedMotion() {
    try {
      return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    } catch (error) {
      return false;
    }
  }

  function captureVideoFrameB64(video) {
    var scratchW = Math.min(480, video.videoWidth || 480);
    var scratchH = Math.max(2, Math.round(scratchW * (video.videoHeight || 270) / (video.videoWidth || 480)));
    var scratch = document.createElement("canvas");
    scratch.width = scratchW;
    scratch.height = scratchH;
    var sctx = scratch.getContext("2d", { willReadFrequently: true });
    if (!sctx) {
      throw new Error("OPENCV TRACKER ERROR: frame capture context unavailable");
    }
    sctx.drawImage(video, 0, 0, scratchW, scratchH);
    // Throws SecurityError on cross-origin-tainted video: callers surface
    // OPENCV_HUD_CROSS_ORIGIN_ERROR explicitly (never a fake box).
    return scratch.toDataURL("image/jpeg", 0.72);
  }

  function openCvHudSetError(hud, message) {
    hud.error = String(message || "OPENCV TRACKER ERROR");
    hud.mode = "error";
    hud.inFlight = false;
  }

  function startOpenCvHud(video, roiBox) {
    if (state.opencvHud) {
      stopOpenCvHud();
    }
    var targetVideo = video && video.isConnected ? video : null;
    if (!targetVideo) {
      try { targetVideo = pickCaptureVideo(); } catch (error) { targetVideo = null; }
    }
    if (!targetVideo) {
      return null;
    }
    var host = document.createElement("div");
    host.className = "doomfilter-overlay-host doomfilter-opencv-host";
    host.setAttribute("data-doomfilter", "opencv-hud");
    host.setAttribute("aria-hidden", "true");
    var canvas = document.createElement("canvas");
    canvas.className = "doomfilter-opencv-canvas";
    canvas.setAttribute("aria-hidden", "true");
    host.appendChild(canvas);
    document.body.appendChild(host);
    var roiNorm = null;
    if (roiBox && typeof roiBox === "object") {
      var rx = Number(roiBox.x), ry = Number(roiBox.y), rw = Number(roiBox.w), rh = Number(roiBox.h);
      if (Number.isFinite(rx) && Number.isFinite(ry) && Number.isFinite(rw) && Number.isFinite(rh) && rw > 0.01 && rh > 0.01) {
        roiNorm = { x: rx, y: ry, w: rw, h: rh };
      }
    }
    var hud = {
      host: host,
      canvas: canvas,
      ctx: canvas.getContext ? canvas.getContext("2d") : null,
      video: targetVideo,
      box: null,
      targetBox: null,
      hasTarget: false,
      lost: false,
      sessionId: null,
      trackerName: "",
      targetType: "",
      latencyMs: null,
      port: null,
      inFlight: false,
      lastSendAt: 0,
      boxTimes: [],
      scores: {},
      mode: "starting",
      error: null,
      verdict: "",
      danger: false,
      result: null,
      visible: true,
      tearingDown: false,
      rafId: 0,
      locationKey: currentLocationKey(),
      reducedMotion: opencvHudReducedMotion(),
      startedAt: Date.now()
    };
    hud.pendingResultCard = null;
    var stripEl = document.createElement("div");
    stripEl.className = "doomfilter-opencv-strip";
    stripEl.setAttribute("role", "status");
    function makeStripSpan(cls) {
      var spanEl = document.createElement("span");
      spanEl.className = cls;
      return spanEl;
    }
    var stripStatus = makeStripSpan("doomfilter-opencv-strip-status");
    stripStatus.textContent = "SCANNING";
    var stripCore = makeStripSpan("doomfilter-opencv-strip-num");
    var stripSwap = makeStripSpan("doomfilter-opencv-strip-num");
    var stripAi = makeStripSpan("doomfilter-opencv-strip-num");
    var stripFps = makeStripSpan("doomfilter-opencv-strip-num");
    var stripLatency = makeStripSpan("doomfilter-opencv-strip-num");
    var stripDividers = [];
    [stripStatus, stripCore, stripSwap, stripAi, stripFps, stripLatency].forEach(function (part, idx, arr) {
      stripEl.appendChild(part);
      if (idx < arr.length - 1) {
        var divider = makeStripSpan("doomfilter-opencv-strip-divider");
        divider.setAttribute("aria-hidden", "true");
        stripDividers.push(divider);
        stripEl.appendChild(divider);
      }
    });
    var stripClose = document.createElement("button");
    stripClose.type = "button";
    stripClose.className = "doomfilter-opencv-strip-close";
    stripClose.textContent = "\u00d7";
    stripClose.setAttribute("aria-label", "Stop tracking");
    stripClose.addEventListener("click", function (event) {
      event.stopPropagation();
      var pending = hud.pendingResultCard || null;
      stopOpenCvHud();
      if (pending) {
        showRoiResultCard(pending.analysis, pending.triggers);
      }
    });
    stripEl.appendChild(stripClose);
    hud.stripEl = stripEl;
    hud.stripEls = {
      status: stripStatus,
      core: stripCore,
      swap: stripSwap,
      ai: stripAi,
      fps: stripFps,
      latency: stripLatency,
      dividers: stripDividers,
      close: stripClose
    };
    host.appendChild(stripEl);
    state.opencvHud = hud;
    var firstFrame = null;
    try {
      firstFrame = captureVideoFrameB64(targetVideo);
    } catch (error) {
      openCvHudSetError(hud, OPENCV_HUD_CROSS_ORIGIN_ERROR);
      openCvHudTick();
      return hud;
    }
    try {
      hud.port = ext.runtime.connect({ name: "doomfilter-opencv-track" });
    } catch (error) {
      openCvHudSetError(hud, "OPENCV TRACKER ERROR: " + String((error && error.message) || error));
      openCvHudTick();
      return hud;
    }
    if (hud.port && hud.port.onMessage && typeof hud.port.onMessage.addListener === "function") {
      hud.port.onMessage.addListener(function (message) {
        openCvHudPortMessage(hud, message);
      });
    }
    if (hud.port && hud.port.onDisconnect && typeof hud.port.onDisconnect.addListener === "function") {
      hud.port.onDisconnect.addListener(function () {
        if (state.opencvHud === hud && !hud.tearingDown && !hud.error) {
          openCvHudSetError(hud, "OPENCV TRACKER ERROR: tracking port disconnected");
          hud.inFlight = false;
        }
      });
    }
    try {
      hud.port.postMessage({ type: "INIT", frame_b64: firstFrame, crop_box: roiNorm });
      hud.mode = "acquiring";
    } catch (error) {
      openCvHudSetError(hud, "OPENCV TRACKER ERROR: " + String((error && error.message) || error));
    }
    openCvHudTick();
    return hud;
  }

  function stopOpenCvHud() {
    var hud = state.opencvHud;
    if (!hud) {
      return;
    }
    state.opencvHud = null;
    hud.tearingDown = true;
    if (hud.port) {
      try {
        if (hud.sessionId) {
          hud.port.postMessage({ type: "CLOSE", session_id: hud.sessionId });
        }
        if (typeof hud.port.disconnect === "function") {
          hud.port.disconnect();
        }
      } catch (error) { /* port already gone; background reaps on disconnect */ }
      hud.port = null;
    }
    if (hud.rafId) {
      try { cancelAnimationFrame(hud.rafId); } catch (error) { /* ignore */ }
      hud.rafId = 0;
    }
    if (hud.host) {
      releaseHostPopover(hud.host);
      try { hud.host.remove(); } catch (error) { /* ignore */ }
    }
  }

  function openCvHudPortMessage(hud, message) {
    if (state.opencvHud !== hud || !message || typeof message !== "object") {
      return;
    }
    if (message.type === "INIT_OK") {
      hud.sessionId = message.session_id || hud.sessionId;
      hud.trackerName = message.tracker_name ? String(message.tracker_name) : hud.trackerName;
      hud.targetType = message.target_type ? String(message.target_type) : hud.targetType;
      if (typeof message.latency_ms === "number") {
        hud.latencyMs = message.latency_ms;
      }
      if (message.box && typeof message.box === "object") {
        hud.targetBox = {
          x: Number(message.box.x) || 0,
          y: Number(message.box.y) || 0,
          w: Number(message.box.w) || 0,
          h: Number(message.box.h) || 0
        };
        hud.box = Object.assign({}, hud.targetBox);
        hud.hasTarget = hud.targetBox.w > 0 && hud.targetBox.h > 0;
        hud.lost = false;
      }
      if (hud.mode === "starting") {
        hud.mode = "acquiring";
      }
      return;
    }
    if (message.type === "BOX") {
      hud.inFlight = false;
      if (message.tracker_name) {
        hud.trackerName = String(message.tracker_name);
      }
      if (typeof message.latency_ms === "number") {
        hud.latencyMs = message.latency_ms;
      }
      hud.boxTimes.push(Date.now());
      hud.boxTimes = hud.boxTimes.filter(function (t) { return Date.now() - t < 1000; });
      if (message.tracking && message.box && typeof message.box === "object") {
        hud.targetBox = {
          x: Number(message.box.x) || 0,
          y: Number(message.box.y) || 0,
          w: Number(message.box.w) || 0,
          h: Number(message.box.h) || 0
        };
        if (!hud.box) {
          hud.box = Object.assign({}, hud.targetBox);
        }
        hud.hasTarget = hud.targetBox.w > 0 && hud.targetBox.h > 0;
        hud.lost = false;
      } else if (message.lost || message.tracking === false) {
        hud.lost = true;
      }
      return;
    }
    if (message.type === "ERROR") {
      hud.inFlight = false;
      openCvHudSetError(hud, "OPENCV TRACKER ERROR: " + String(message.error || "unknown OpenCV error"));
    }
  }

  function openCvHudUpdateStep(step) {
    var hud = state.opencvHud;
    if (!hud || !step || typeof step !== "object") {
      return;
    }
    var stepId = String(step.step_id || "");
    if (OPENCV_HUD_MODEL_STEPS[stepId] || step.model) {
      hud.scores[stepId] = {
        model: step.model ? String(step.model) : stepId,
        score: typeof step.score === "number" ? step.score : null,
        status: String(step.status || ""),
        modelStatus: step.model_status ? String(step.model_status) : "",
        latencyMs: typeof step.latency_ms === "number" ? step.latency_ms : null
      };
    }
  }

  function openCvHudUpdateFromSteps(steps) {
    if (!state.opencvHud || !Array.isArray(steps)) {
      return;
    }
    steps.forEach(openCvHudUpdateStep);
  }

  function openCvHudSetResult(analysis) {
    var hud = state.opencvHud;
    if (!hud) {
      var video = state.video && state.video.isConnected ? state.video : null;
      var firstBox = analysis && Array.isArray(analysis.face_boxes) && analysis.face_boxes.length
        ? analysis.face_boxes[0]
        : null;
      hud = startOpenCvHud(video, firstBox ? { x: firstBox.x, y: firstBox.y, w: firstBox.w, h: firstBox.h } : null);
      if (!hud) {
        return;
      }
    }
    var verdict = String((analysis && analysis.verdict) || "UNKNOWN").toUpperCase();
    hud.verdict = verdict;
    hud.result = analysis || null;
    hud.danger = verdict === "DEEPFAKE_DETECTED" || verdict === "SUSPICIOUS_MANIPULATION" ||
      verdict === "VOICE_CLONE_DETECTED" || verdict === "AI_GENERATED";
    if (hud.mode !== "error") {
      hud.mode = "locked";
    }
    var trace = analysis && Array.isArray(analysis.model_trace) ? analysis.model_trace : [];
    trace.forEach(function (entry) {
      if (!entry || !entry.model) return;
      var name = String(entry.model);
      var key = null;
      if (/gend/i.test(name)) key = "gend";
      else if (/wvolf/i.test(name)) key = "wvolf";
      else if (/ff\+\+/i.test(name)) key = "ffpp";
      else if (/siglip/i.test(name)) key = "siglip";
      else if (/raiw/i.test(name)) key = "raiw_fft";
      else if (/provenance/i.test(name)) key = "provenance";
      else if (/fact-check/i.test(name)) key = "factcheck";
      if (key && !hud.scores[key]) {
        hud.scores[key] = {
          model: name,
          score: typeof entry.score === "number" ? entry.score : null,
          status: "",
          modelStatus: String(entry.status || ""),
          latencyMs: typeof entry.latency_ms === "number" ? entry.latency_ms : null
        };
      }
    });
  }

  function openCvHudSendFrame(hud) {
    if (!hud.port || !hud.sessionId || hud.inFlight || hud.error) {
      return;
    }
    hud.inFlight = true;
    hud.lastSendAt = Date.now();
    var frame = null;
    try {
      frame = captureVideoFrameB64(hud.video);
    } catch (error) {
      hud.inFlight = false;
      openCvHudSetError(hud, OPENCV_HUD_CROSS_ORIGIN_ERROR);
      return;
    }
    try {
      hud.port.postMessage({ type: "FRAME", session_id: hud.sessionId, frame_b64: frame });
    } catch (error) {
      hud.inFlight = false;
      openCvHudSetError(hud, "OPENCV TRACKER ERROR: " + String((error && error.message) || error));
    }
  }

  function openCvHudScoreText(score) {
    return typeof score === "number" && Number.isFinite(score)
      ? String(Math.round(Math.max(0, Math.min(1, score)) * 100)) + "%"
      : "--%";
  }

  function drawOpenCvHud(hud, geom) {
    var ctx = hud.ctx;
    var rectW = geom.rendered.width;
    var rectH = geom.rendered.height;
    ctx.clearRect(0, 0, geom.cssW, geom.cssH);
    if (!hud.visible || hud.error) {
      return;
    }
    if (!hud.hasTarget || !hud.box) {
      return;
    }
    var ox = geom.originX;
    var oy = geom.originY;
    var boxPx = {
      x: ox + hud.box.x * rectW,
      y: oy + hud.box.y * rectH,
      w: hud.box.w * rectW,
      h: hud.box.h * rectH
    };
    var locked = hud.mode === "locked";
    var result = hud.result || {};
    var scorePct = typeof result.deepfake_score === "number"
      ? (Math.max(0, Math.min(1, result.deepfake_score)) * 100).toFixed(1) + "%"
      : "--%";
    var tagText;
    var tagFill;
    var tagColor;
    if (hud.lost) {
      tagText = "RE-ACQUIRING";
      tagFill = "#18181B";
      tagColor = "#FB7185";
    } else if (locked && hud.danger) {
      tagText = "FAKE " + scorePct;
      tagFill = "#E11D48";
      tagColor = "#FFFFFF";
    } else if (locked) {
      tagText = "REAL " + scorePct;
      tagFill = "#10B981";
      tagColor = "#07090B";
    } else {
      tagText = "SCANNING";
      tagFill = "#10B981";
      tagColor = "#07090B";
    }
    var frameStroke = hud.lost
      ? "rgba(251, 113, 133, 0.75)"
      : (locked && hud.danger ? "rgba(225, 29, 72, 0.55)" : "rgba(16, 185, 129, 0.55)");
    var cornerColor = hud.lost
      ? "#FB7185"
      : (locked && hud.danger ? "#E11D48" : "#10B981");
    ctx.save();
    ctx.strokeStyle = frameStroke;
    if (hud.lost) {
      ctx.setLineDash([6, 4]);
    }
    ctx.lineWidth = 1.5;
    ctx.strokeRect(boxPx.x, boxPx.y, boxPx.w, boxPx.h);
    ctx.setLineDash([]);
    ctx.strokeStyle = cornerColor;
    ctx.lineWidth = 2;
    ctx.lineCap = "square";
    var arm = 14;
    var corners = [
      [boxPx.x, boxPx.y, 1, 1],
      [boxPx.x + boxPx.w, boxPx.y, -1, 1],
      [boxPx.x, boxPx.y + boxPx.h, 1, -1],
      [boxPx.x + boxPx.w, boxPx.y + boxPx.h, -1, -1]
    ];
    ctx.beginPath();
    corners.forEach(function (c) {
      ctx.moveTo(c[0] + c[2] * arm, c[1]);
      ctx.lineTo(c[0], c[1]);
      ctx.lineTo(c[0], c[1] + c[3] * arm);
    });
    ctx.stroke();
    ctx.restore();
    // Single-line corner tag flush on the box's top-left edge.
    ctx.save();
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    var tagW = Math.ceil(ctx.measureText(tagText).width) + 12;
    var tagH = 18;
    var tagX = boxPx.x;
    var tagY = boxPx.y - tagH;
    if (tagY < oy + 2) {
      tagY = boxPx.y;
    }
    if (tagX + tagW > ox + rectW - 2) {
      tagX = Math.max(ox + 2, ox + rectW - 2 - tagW);
    }
    ctx.fillStyle = tagFill;
    ctx.fillRect(tagX, tagY, tagW, tagH);
    ctx.fillStyle = tagColor;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(tagText, tagX + 6, tagY + tagH / 2 + 0.5);
    ctx.restore();
  }

  function openCvHudUpdateStrip(hud, geom) {
    var stripEl = hud.stripEl;
    var els = hud.stripEls;
    if (!stripEl || !els) {
      return;
    }
    if (!hud.visible) {
      stripEl.hidden = true;
      return;
    }
    stripEl.hidden = false;
    var result = hud.result || {};
    var scores = hud.scores || {};
    function scoreOf(key) {
      var entry = scores[key];
      return entry && typeof entry.score === "number" ? entry.score : null;
    }
    var statusText;
    var statusClass = "doomfilter-opencv-strip-status";
    var showNumbers = true;
    if (hud.error) {
      var reason = hud.error === OPENCV_HUD_CROSS_ORIGIN_ERROR
        ? "CROSS-ORIGIN VIDEO BLOCKED LIVE FRAME ACCESS"
        : String(hud.error).replace(/^OPENCV TRACKER ERROR:\s*/, "");
      statusText = "OPENCV ERR: " + reason;
      statusClass += " is-error";
      showNumbers = false;
    } else if (hud.mode === "locked" && hud.danger) {
      var fakePct = typeof result.deepfake_score === "number"
        ? (Math.max(0, Math.min(1, result.deepfake_score)) * 100).toFixed(1) + "%"
        : "--%";
      statusText = "FAKE " + fakePct;
      statusClass += " is-fake";
    } else if (hud.mode === "locked") {
      var realPct = typeof result.deepfake_score === "number"
        ? (Math.max(0, Math.min(1, result.deepfake_score)) * 100).toFixed(1) + "%"
        : "--%";
      statusText = "REAL " + realPct;
      statusClass += " is-real";
    } else if (hud.lost) {
      statusText = "RE-ACQUIRING";
      statusClass += " is-lost";
    } else {
      statusText = "SCANNING";
      statusClass += " is-scanning";
    }
    var visualCore = scoreOf("gend") !== null ? scoreOf("gend") : scoreOf("wvolf");
    var faceSwap = typeof result.face_swap_score === "number" ? result.face_swap_score : (scoreOf("ffpp") !== null ? scoreOf("ffpp") : scoreOf("wvolf"));
    var aiSynth = typeof result.ai_generated_score === "number" ? result.ai_generated_score : (scoreOf("siglip") !== null ? scoreOf("siglip") : scoreOf("raiw_fft"));
    var now = Date.now();
    hud.boxTimes = hud.boxTimes.filter(function (t) { return now - t < 1000; });
    var next = {
      status: statusText,
      style: statusClass,
      core: showNumbers ? "CORE " + openCvHudScoreText(visualCore) : "",
      swap: showNumbers ? "SWAP " + openCvHudScoreText(faceSwap) : "",
      ai: showNumbers ? "AI " + openCvHudScoreText(aiSynth) : "",
      fps: showNumbers ? (hud.video && hud.video.paused ? "PAUSED" : hud.boxTimes.length + " FPS") : "",
      latency: showNumbers ? (hud.video && hud.video.paused ? "--ms" : (typeof hud.latencyMs === "number" ? hud.latencyMs + "ms" : "--ms")) : "",
      error: hud.error ? "1" : ""
    };
    var cacheKey = [next.status, next.style, next.core, next.swap, next.ai, next.fps, next.latency, next.error].join("|");
    if (hud._stripCacheKey !== cacheKey) {
      hud._stripCacheKey = cacheKey;
      els.status.textContent = next.status;
      els.status.className = next.style;
      els.core.textContent = next.core;
      els.swap.textContent = next.swap;
      els.ai.textContent = next.ai;
      els.fps.textContent = next.fps;
      els.latency.textContent = next.latency;
      var numericEls = [els.core, els.swap, els.ai, els.fps, els.latency];
      numericEls.forEach(function (el) { el.hidden = !showNumbers; });
      els.dividers.forEach(function (el) { el.hidden = !showNumbers; });
      stripEl.classList.toggle("is-error", Boolean(hud.error));
    }
    if (geom) {
      var stripW = stripEl.offsetWidth || 0;
      var stripH = stripEl.offsetHeight || 0;
      if (stripW > 0 && stripH > 0) {
        var maxLeft = geom.originX + Math.max(8, geom.rendered.width - stripW - 8);
        var left = geom.originX + geom.rendered.width - stripW - 14;
        left = Math.min(maxLeft, Math.max(geom.originX + 8, left));
        var top = geom.originY + geom.rendered.height - 54 - stripH;
        top = Math.max(geom.originY + 8, top);
        stripEl.style.left = left + "px";
        stripEl.style.top = top + "px";
        stripEl.style.right = "auto";
        stripEl.style.bottom = "auto";
      }
    }
  }

  function openCvHudTick() {
    var hud = state.opencvHud;
    if (!hud) {
      return;
    }
    hud.rafId = 0;
    var video = hud.video;
    if (!video || !video.isConnected || currentLocationKey() !== hud.locationKey) {
      stopOpenCvHud();
      return;
    }
    if (!positionHostToVideo(hud.host, video)) {
      hud.rafId = window.requestAnimationFrame(openCvHudTick);
      return;
    }
    var hostRect = hud.host.getBoundingClientRect();
    var videoRect = video.getBoundingClientRect();
    var cssW = Math.max(1, Math.round(hostRect.width));
    var cssH = Math.max(1, Math.round(hostRect.height));
    var dpr = 1;
    try { dpr = Math.max(1, window.devicePixelRatio || 1); } catch (error) { dpr = 1; }
    var targetW = Math.round(cssW * dpr);
    var targetH = Math.round(cssH * dpr);
    if (hud.canvas.width !== targetW || hud.canvas.height !== targetH) {
      hud.canvas.width = targetW;
      hud.canvas.height = targetH;
    }
    var roi = window.DoomFilterROI || null;
    var fit = "contain";
    try { fit = String(getComputedStyle(video).objectFit || "contain"); } catch (error) { fit = "contain"; }
    var rendered = roi && roi.computeRenderedVideoRect
      ? roi.computeRenderedVideoRect({ width: videoRect.width, height: videoRect.height }, video.videoWidth, video.videoHeight, fit)
      : { x: 0, y: 0, width: videoRect.width, height: videoRect.height };
    var ctx = hud.ctx;
    if (ctx) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      // Frame pump: ~18Hz, one request in flight, paused while paused.
      if (hud.port && hud.sessionId && !hud.error && !hud.inFlight && !video.paused &&
          Date.now() - hud.lastSendAt >= OPENCV_HUD_SEND_INTERVAL_MS) {
        openCvHudSendFrame(hud);
      }
      if (hud.box && hud.targetBox) {
        var alpha = OPENCV_HUD_LERP_ALPHA;
        hud.box.x += (hud.targetBox.x - hud.box.x) * alpha;
        hud.box.y += (hud.targetBox.y - hud.box.y) * alpha;
        hud.box.w += (hud.targetBox.w - hud.box.w) * alpha;
        hud.box.h += (hud.targetBox.h - hud.box.h) * alpha;
      }
      var hudGeom = {
        cssW: cssW,
        cssH: cssH,
        originX: videoRect.left - hostRect.left + rendered.x,
        originY: videoRect.top - hostRect.top + rendered.y,
        rendered: rendered
      };
      drawOpenCvHud(hud, hudGeom);
      openCvHudUpdateStrip(hud, hudGeom);
    }
    if (state.opencvHud === hud) {
      hud.rafId = window.requestAnimationFrame(openCvHudTick);
    }
  }

  function toggleOpenCvHud(analysis) {
    if (state.opencvHud) {
      stopOpenCvHud();
      return false;
    }
    var video = state.video && state.video.isConnected ? state.video : null;
    var firstBox = analysis && Array.isArray(analysis.face_boxes) && analysis.face_boxes.length
      ? analysis.face_boxes[0]
      : null;
    startOpenCvHud(video, firstBox ? { x: firstBox.x, y: firstBox.y, w: firstBox.w, h: firstBox.h } : null);
    if (state.opencvHud && analysis) {
      openCvHudSetResult(analysis);
    }
    return Boolean(state.opencvHud);
  }

  root.DoomFilterOpenCvHud = Object.freeze({
    start: startOpenCvHud,
    stop: stopOpenCvHud,
    updateStep: openCvHudUpdateStep,
    updateFromSteps: openCvHudUpdateFromSteps,
    setResult: openCvHudSetResult,
    toggle: toggleOpenCvHud
  });

  async function analyzeRoiSelection() {
    var st = state.roiStudio;
    if (!st || st.analyzing) return;
    st.analyzing = true;
    var video = st.video;
    var roi = window.DoomFilterROI || null;
    var cropBox = st.fullFrame
      ? { x: 0, y: 0, w: 1, h: 1 }
      : roi && roi.clampCropBox
        ? roi.clampCropBox(st.box)
        : st.box;
    var range = st.isLive ? null : { startSec: st.startSec, endSec: st.endSec };
    var includeAudio = Boolean(st.includeAudioLipsync);
    var includeFactcheck = st.includeFactCheck !== false;
    var apiKey = st.apiKey || "";
    var requestUrl = st.url || resolveActiveVideoPermalink() || window.location.href;
    var requestTitle = st.videoTitle || document.title || "";
    var harvested = { segments: [], source: "none" };
    if (includeFactcheck) {
      try {
        harvested = await harvestScopedTranscript(range, video);
      } catch (harvestError) {
        harvested = { segments: [], source: "none" };
      }
    }
    closeRoiStudio({ restore: false });
    startOpenCvHud(video, cropBox);
    var badgeText = range && roi && roi.formatRangeBadge ? roi.formatRangeBadge(range.startSec, range.endSec) : null;
    handleScanProgress({
      status: "running",
      videoId: currentVideoId(),
      startedAt: Date.now(),
      armed: 0,
      steps: [{
        step_id: "deepfake",
        status: "running",
        message: badgeText ? "Analyzing ROI frames (" + badgeText + ")\u2026" : "Analyzing deepfake frames\u2026",
        elapsed_sec: 0
      }]
    });
    try {
      var captureMessage = { count: 6, maxWidth: 960, quality: 0.85 };
      if (range) {
        captureMessage.startSec = range.startSec;
        captureMessage.endSec = range.endSec;
      }
      var captured = await captureVideoFrames(captureMessage);
      var frames = [];
      var timestamps = [];
      var captureSource = null;
      if (captured && captured.ok) {
        frames = captured.frames_base64 || [];
        timestamps = captured.timestamps_sec || [];
        captureSource = "canvas";
      } else if (captured && captured.tainted) {
        // Studio is already closed; screenshot shots need no hiding, but the
        // helper still honors the two-rAF paint rule before each shot.
        var shots = await captureFramesViaTabShots(video, captured);
        frames = shots.frames_base64 || [];
        timestamps = shots.timestamps_sec || [];
        captureSource = frames.length ? "tab_capture" : null;
      }
      if (!frames.length) {
        stopOpenCvHud();
        handleScanProgress({ status: "complete", videoId: currentVideoId(), steps: [] });
        showRoiResultCard({ status: "FAILED", verdict: "UNKNOWN", plain_verdict: "UNKNOWN \u2014 COULD NOT VERIFY", plain_reason: "No frames could be captured from the selected region. Play the video and try again." }, []);
        return;
      }
      var payload = {
        url: requestUrl,
        video_title: requestTitle ? String(requestTitle).slice(0, 300) : undefined,
        video_frames: frames.slice(0, 8),
        frame_timestamps_sec: timestamps.slice(0, 8),
        capture_source: captureSource || undefined,
        crop_box: cropBox,
        page_metadata: extractPageAuthenticityMetadata()
      };
      if (range) {
        payload.start_sec = range.startSec;
        payload.end_sec = range.endSec;
      }
      if (includeAudio) {
        payload.include_audio_lipsync = true;
      }
      payload.include_factcheck = includeFactcheck;
      payload.transcript_segments = harvested.segments;
      if (harvested.source && harvested.source !== "none") {
        payload.transcript_source = harvested.source;
      }
      var response = await sendRuntimeMessage({
        type: "DOOMFILTER_DEEPFAKE_SCAN",
        payload: payload,
        apiKey: apiKey || undefined
      });
      if (response && response.ok && response.data) {
        showRoiResultCard(response.data.deepfake_analysis || {}, response.data.triggers || []);
        openCvHudSetResult(response.data.deepfake_analysis || {});
        if (Array.isArray(response.data.triggers) && response.data.triggers.length && state.timeline) {
          state.timeline.deepfake_analysis = response.data.deepfake_analysis || null;
        }
      } else {
        stopOpenCvHud();
        handleScanProgress({ status: "complete", videoId: currentVideoId(), steps: [] });
        showRoiResultCard({
          status: "FAILED",
          verdict: "UNKNOWN",
          plain_verdict: "UNKNOWN \u2014 COULD NOT VERIFY",
          plain_reason: response && response.error ? String(response.error) : "Deepfake scan failed."
        }, []);
      }
    } catch (error) {
      stopOpenCvHud();
      handleScanProgress({ status: "complete", videoId: currentVideoId(), steps: [] });
      showRoiResultCard({ status: "FAILED", verdict: "UNKNOWN" }, []);
    }
  }

  function registerMessageListener() {
    ext.runtime.onMessage.addListener(function (message, sender, sendResponse) {
      if (!message || typeof message !== "object") {
        return false;
      }

      if (message.type === "DOOMFILTER_PING") {
        var pingVideo = state.video && state.video.isConnected ? state.video : null;
        if (!pingVideo) {
          try { pingVideo = pickCaptureVideo(); } catch (error) { pingVideo = null; }
        }
        var pingDuration = pingVideo ? Number(pingVideo.duration) : NaN;
        sendResponse({
          ok: true,
          armed: Boolean(state.timeline),
          checkpoints: state.triggers.length,
          videoFound: Boolean(pingVideo),
          duration: Number.isFinite(pingDuration) ? pingDuration : null,
          currentTime: pingVideo ? Number(pingVideo.currentTime) || 0 : 0,
          resolvedVideoUrl: resolveActiveVideoPermalink(),
          ccOn: Boolean((function () { try { var b = document.querySelector(".ytp-subtitles-button"); return b && b.getAttribute("aria-pressed") === "true"; } catch (error) { return false; } })()),
          platform: platformForCurrentHost(),
          isLive: Boolean(pingVideo && (!Number.isFinite(pingDuration) || pingDuration <= 0))
        });
        return false;
      }

      if (message.type === "DOOMFILTER_OPEN_ROI_PICKER") {
        openRoiStudio(message).then(function (result) {
          sendResponse(result || { ok: false, error: "picker-failed" });
        }).catch(function (error) {
          sendResponse({ ok: false, error: error && error.message ? error.message : String(error) });
        });
        return true;
      }

      if (message.type === "DOOMFILTER_DEEPFAKE_RESULT") {
        try {
          if (messageVideoIdMatches(message) && message.deepfake_analysis) {
            showRoiResultCard(message.deepfake_analysis, message.triggers || []);
            openCvHudSetResult(message.deepfake_analysis);
          }
        } catch (error) {
          /* result card is ambient; persisted popup state still renders */
        }
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "DOOMFILTER_ARM") {
        try {
          var result = armTimeline(message.timeline);
          sendResponse(Object.assign({ ok: true }, result));
        } catch (error) {
          sendResponse({ ok: false, error: error && error.message ? error.message : String(error) });
        }
        return false;
      }

      if (message.type === "DOOMFILTER_CLEAR_TIMELINE") {
        try {
          if (messageVideoIdMatches(message)) {
            clearTimelineState();
          }
        } catch (error) {
          /* ambient; the new scan re-arms from scratch regardless */
        }
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "DOOMFILTER_SCAN_STARTED") {
        try {
          if (messageVideoIdMatches(message)) {
            clearTimelineState();
            handleScanProgress({
              status: "running",
              videoId: message.videoId || currentVideoId(),
              startedAt: Date.now(),
              armed: 0,
              steps: [{
                step_id: "scan",
                status: "running",
                message: "Scanning video...",
                elapsed_sec: 0
              }]
            });
          }
        } catch (error) {
          /* badge is ambient; background progress mounts it regardless */
        }
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "DOOMFILTER_SCAN_ENDED") {
        try {
          removeScanPill();
        } catch (error) {
          /* ambient */
        }
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "DOOMFILTER_SCAN_PROGRESS") {
        try {
          if (messageVideoIdMatches(message)) {
            handleScanProgress(Object.assign({}, message.scan, {
              videoId: (message.scan && message.scan.videoId) || message.videoId || null
            }));
            openCvHudUpdateFromSteps(message.scan && message.scan.steps);
          }
        } catch (error) {
          /* pill is ambient; never break scanning */
        }
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "DOOMFILTER_POT_READY") {
        try {
          if (messageVideoIdMatches(message)) {
            state.potReadyLocationKey = currentLocationKey();
          }
        } catch (error) { /* ambient */ }
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "DOOMFILTER_APPEND_TRIGGERS") {
        try {
          if (!messageVideoIdMatches(message)) {
            // Late append from a previous SPA video — never arm it here.
            sendResponse({ ok: true, ignored: "videoId-mismatch", checkpoints: state.triggers.length });
            return false;
          }
          if (message.deepfake_analysis && state.timeline) {
            state.timeline.deepfake_analysis = message.deepfake_analysis;
          }
          var appendResult = appendTriggers(message.triggers);
          sendResponse(Object.assign({ ok: true }, appendResult));
        } catch (error) {
          sendResponse({ ok: false, error: error && error.message ? error.message : String(error) });
        }
        return false;
      }

      if (message.type === "DOOMFILTER_CAPTURE_FRAMES") {
        captureVideoFrames(message).then(function (result) {
          sendResponse(result);
        }).catch(function (error) {
          sendResponse({ ok: false, error: error && error.message ? error.message : String(error) });
        });
        return true;
      }

      if (message.type === "DOOMFILTER_GET_LIVE_CAPTIONS") {
        try {
          var trackSegments = collectTextTrackSegments();
          if (trackSegments.length >= 3) {
            sendResponse({ ok: true, segments: trackSegments, transcript_source: "browser_text_tracks" });
            return false;
          }
          state.captionPollEnabledUntil = Date.now() + 30000;
          sendResponse({ ok: true, segments: getLiveCaptionSegments() });
        } catch (error) {
          sendResponse({ ok: false, segments: [], error: error && error.message ? error.message : String(error) });
        }
        return false;
      }

      return false;
    });
  }

  // -------------------------------------------------------------------------
  // Boot
  // -------------------------------------------------------------------------

  function bindGlobalEvents() {
    window.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && state.opencvHud) {
        stopOpenCvHud();
      }
    });
    window.addEventListener("keydown", function (event) {
      if ((event.metaKey || event.ctrlKey) && String(event.key || "").toLowerCase() === "j") {
        if (event.repeat) {
          return;
        }
        var target = event.target;
        var inEditable = Boolean(target) && (
          target.isContentEditable === true ||
          (typeof target.closest === "function" && target.closest("input, textarea, select, [contenteditable]"))
        );
        if (inEditable) {
          return;
        }
        event.preventDefault();
        edgeDockActivate();
      }
    });
    var observerTarget = document.documentElement || document;
    if (observerTarget && typeof MutationObserver !== "undefined") {
      var observer = new MutationObserver(function () {
        scheduleDiscovery(120);
      });
      try {
        observer.observe(observerTarget, { childList: true, subtree: true });
      } catch (error) {
        /* ignore */
      }
    }

    window.addEventListener("popstate", handleNavigationSignal);
    window.addEventListener("hashchange", handleNavigationSignal);
    window.addEventListener("yt-navigate-finish", handleNavigationSignal, true);
    document.addEventListener("yt-navigate-finish", handleNavigationSignal, true);
    document.addEventListener("yt-page-data-updated", handleNavigationSignal, true);
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    document.addEventListener("webkitfullscreenchange", handleFullscreenChange);
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden) {
        scheduleDiscovery(0);
      }
    });
    window.addEventListener("pagehide", handlePageHide);
    window.addEventListener("resize", updateMarkersPosition);
    window.addEventListener("scroll", updateMarkersPosition, { passive: true });
    window.addEventListener("beforeunload", handlePageHide);
  }

  function init() {
    if (state.initialized) {
      return;
    }
    state.initialized = true;

    registerMessageListener();
    bindStorageListener();
    bindGlobalEvents();
    loadSettings();
    discoverVideo();

    state.discoveryIntervalId = window.setInterval(function () {
      discoverVideo();
    }, PERIODIC_DISCOVERY_MS);

    // Hybrid live-caption polling (500ms, as in live-fact-checker). The reader
    // is a no-op on pages without a caption surface.
    resetLiveCaptions(currentLocationKey());
    window.setTimeout(captureLiveCaption, 300);
    window.setTimeout(captureLiveCaption, 800);
    state.captionPollTimer = window.setInterval(captureLiveCaption, CAPTION_POLL_MS);
  }

  init();
})();
