/* DoomFilter background worker (MV3 service worker on Chrome builds,
 * background page via "scripts" on Firefox; packaging rewrites the manifest
 * background key per browser).
 *
 * Owns the POST /analyze/stream fetch so closing the popup does not kill an
 * in-progress scan. Forwards each part_ready chunk to the tab's content
 * script (DOOMFILTER_APPEND_TRIGGERS) and persists live progress in
 * storage.session (local fallback) for the popup to render.
 */
(function () {
  "use strict";

  var BACKEND_URL = "http://127.0.0.1:8000";
  var ext = globalThis.browser || globalThis.chrome;
  if (!ext || !ext.runtime || !ext.runtime.onMessage) {
    return;
  }

  var activeScans = new Map(); // tabId -> AbortController

  function sessionStorage() {
    if (ext.storage && ext.storage.session) return ext.storage.session;
    return (ext.storage && ext.storage.local) || null;
  }

  async function persistScan(state) {
    var store = sessionStorage();
    if (!store) return;
    try {
      await store.set({ doomfilterScan: state });
    } catch (error) {
      /* storage is best-effort; streaming continues regardless */
    }
  }

  async function readScanState(tabId) {
    var store = sessionStorage();
    if (!store) return null;
    try {
      var stored = await store.get({ doomfilterScan: null });
      var state = stored && stored.doomfilterScan;
      return state && state.tabId === tabId ? state : null;
    } catch (error) {
      return null;
    }
  }

  function notifyTab(tabId, message) {
    if (!tabId || !ext.tabs || typeof ext.tabs.sendMessage !== "function") return;
    try {
      var result = ext.tabs.sendMessage(tabId, message);
      if (result && typeof result.catch === "function") result.catch(function () {});
    } catch (error) {
      /* content script may not be armed yet; appends are also in session state */
    }
  }

  async function startScan(request) {
    var tabId = request.tabId;
    var url = request.url;
    if (activeScans.has(tabId)) {
      try { activeScans.get(tabId).abort(); } catch (error) {}
    }
    var controller = new AbortController();
    activeScans.set(tabId, controller);

    var state = {
      tabId: tabId,
      url: url,
      status: "running",
      part: 0,
      totalParts: 0,
      armed: 0,
      totalTriggers: 0,
      firstTriggerSec: null,
      deepfakeAnalysis: null,
      detail: "",
      updatedAt: Date.now()
    };
    await persistScan(state);

    function noteTrigger(trigger) {
      state.armed += 1;
      var sec = Number(trigger && trigger.trigger_sec);
      if (Number.isFinite(sec) && (state.firstTriggerSec === null || sec < state.firstTriggerSec)) {
        state.firstTriggerSec = sec;
      }
    }

    try {
      console.log("[DoomFilter] scan transport: background", url);
      var headers = { "Content-Type": "application/json" };
      if (request.apiKey) headers["X-API-Key"] = request.apiKey;
      var streamBody = { url: url, force_refresh: Boolean(request.forceRefresh) };
      if (Array.isArray(request.transcript_segments) && request.transcript_segments.length >= 3) {
        streamBody.transcript_segments = request.transcript_segments;
      }
      if (request.transcript_source) {
        streamBody.transcript_source = String(request.transcript_source);
      }
      var response = await fetch(BACKEND_URL + "/analyze/stream", {
        method: "POST",
        headers: headers,
        body: JSON.stringify(streamBody),
        signal: controller.signal,
        cache: "no-store"
      });
      if (!response.ok || !response.body || typeof response.body.getReader !== "function") {
        var detail = "Backend returned HTTP " + response.status + ".";
        try {
          var errBody = await response.json();
          if (errBody && errBody.detail) detail = String(errBody.detail);
        } catch (error) {}
        throw new Error(detail);
      }

      var reader = response.body.getReader();
      var decoder = new TextDecoder();
      var buffer = "";
      var sawDone = false;
      for (;;) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        var newlineAt;
        while ((newlineAt = buffer.indexOf("\n")) >= 0) {
          var line = buffer.slice(0, newlineAt).trim();
          buffer = buffer.slice(newlineAt + 1);
          if (!line) continue;
          var event;
          try { event = JSON.parse(line); } catch (error) { continue; }
          if (event.type === "cached" && event.payload) {
            var cachedTriggers = Array.isArray(event.payload.triggers) ? event.payload.triggers : [];
            cachedTriggers.forEach(noteTrigger);
            state.deepfakeAnalysis = event.payload.deepfake_analysis || null;
            state.totalTriggers = cachedTriggers.length;
            state.status = "complete";
            notifyTab(tabId, { type: "DOOMFILTER_APPEND_TRIGGERS", triggers: cachedTriggers });
            sawDone = true;
          } else if (event.type === "meta") {
            state.totalParts = Number(event.total_parts) || 0;
          } else if (event.type === "part_ready") {
            state.part = Number(event.part) || state.part;
            state.totalParts = Number(event.total_parts) || state.totalParts;
            var partTriggers = Array.isArray(event.triggers) ? event.triggers : [];
            partTriggers.forEach(noteTrigger);
            notifyTab(tabId, {
              type: "DOOMFILTER_APPEND_TRIGGERS",
              triggers: partTriggers,
              part: state.part,
              totalParts: state.totalParts
            });
          } else if (event.type === "forensics_ready") {
            state.deepfakeAnalysis = event.deepfake_analysis || null;
            if (event.deepfake_trigger) {
              noteTrigger(event.deepfake_trigger);
              notifyTab(tabId, { type: "DOOMFILTER_APPEND_TRIGGERS", triggers: [event.deepfake_trigger] });
            }
          } else if (event.type === "done") {
            state.totalTriggers = Number(event.total_triggers) || state.armed;
            state.cached = Boolean(event.cached);
            state.status = "complete";
            sawDone = true;
          } else if (event.type === "error") {
            state.status = "error";
            state.detail = String(event.detail || "Scan failed.");
          }
          state.updatedAt = Date.now();
          await persistScan(state);
          if (state.status === "error") break;
        }
        if (state.status === "error") break;
      }
      if (!sawDone && state.status === "running") {
        state.status = "error";
        state.detail = "Stream ended unexpectedly. Try Force Rescan.";
      }
    } catch (error) {
      if (error && error.name === "AbortError") {
        state.status = "error";
        state.detail = "Scan cancelled.";
      } else {
        state.status = "error";
        state.detail = error && error.message ? String(error.message) : "Backend offline. Start it with: cd backend && python main.py";
      }
    } finally {
      state.totalTriggers = state.totalTriggers || state.armed;
      state.updatedAt = Date.now();
      await persistScan(state);
      if (activeScans.get(tabId) === controller) activeScans.delete(tabId);
    }
    return state;
  }

  ext.runtime.onMessage.addListener(function (message, sender, sendResponse) {
    if (!message || typeof message !== "object") return false;
    if (message.type === "DOOMFILTER_START_SCAN") {
      startScan(message).then(function () {}, function () {});
      sendResponse({ ok: true });
      return false;
    }
    if (message.type === "DOOMFILTER_GET_SCAN_STATE") {
      readScanState(message.tabId).then(function (state) {
        sendResponse({ ok: true, state: state });
      }, function () { sendResponse({ ok: true, state: null }); });
      return true;
    }
    if (message.type === "DOOMFILTER_CANCEL_SCAN") {
      var controller = activeScans.get(message.tabId);
      if (controller) { try { controller.abort(); } catch (error) {} }
      sendResponse({ ok: true });
      return false;
    }
    return false;
  });
})();
