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

  function scanKey(tabId) {
    return "doomfilterScan_" + tabId;
  }

  function videoIdFromUrl(url) {
    try {
      var parsed = new URL(String(url || ""));
      var v = parsed.searchParams.get("v");
      if (v) return v;
      var m = /\/(?:shorts|live|embed)\/([^/]+)/.exec(parsed.pathname || "");
      if (m) return m[1];
      var xm = /\/status(?:es)?\/([^/]+)/.exec(parsed.pathname || "");
      if (xm) return xm[1];
      var im = /^\/(?:reel|reels|p|tv)\/([^/]+)/.exec(parsed.pathname || "");
      return im ? im[1] : null;
    } catch (error) {
      return null;
    }
  }

  async function persistScan(state, controller) {
    // Superseded scans (aborted by a newer START_SCAN for the same tab) must
    // never overwrite the newer scan's persisted state -- in particular their
    // "Scan cancelled." error landing in finally after the new scan started.
    if (controller && state && state.tabId && activeScans.get(state.tabId) !== controller) {
      return;
    }
    var store = sessionStorage();
    if (!store || !state) return;
    try {
      var record = {};
      record[scanKey(state.tabId)] = state;
      await store.set(record);
    } catch (error) {
      /* storage is best-effort; streaming continues regardless */
    }
  }

  async function readScanState(tabId) {
    var store = sessionStorage();
    if (!store) return null;
    try {
      var key = scanKey(tabId);
      var defaults = { doomfilterScan: null };
      defaults[key] = null;
      var stored = await store.get(defaults);
      var state = (stored && stored[key]) || (stored && stored.doomfilterScan);
      return state && state.tabId === tabId ? state : null;
    } catch (error) {
      return null;
    }
  }

  // --- OpenCV live-tracking relay (content.js <-> backend, via long-lived
  // port) ------------------------------------------------------------------
  // The page CSP cannot fetch 127.0.0.1 directly, so the content HUD
  // streams INIT/FRAME messages here and we POST them to the dedicated
  // /track-opencv/* endpoints, posting INIT_OK/BOX/ERROR straight back.
  // Disconnect (tab close, HUD teardown) always closes the server session.
  var trackApiKeyPromise = null;
  function trackApiKey() {
    if (!trackApiKeyPromise) {
      trackApiKeyPromise = (async function () {
        try {
          if (ext.storage && ext.storage.local) {
            var stored = await ext.storage.local.get({ doomfilterApiKey: "" });
            return String((stored && stored.doomfilterApiKey) || "");
          }
        } catch (error) { /* fall through to keyless */ }
        return "";
      })();
    }
    return trackApiKeyPromise;
  }

  async function callTrackEndpoint(path, body) {
    var headers = { "Content-Type": "application/json" };
    var apiKey = await trackApiKey();
    if (apiKey) headers["X-API-Key"] = apiKey;
    var response = await fetch(BACKEND_URL + path, {
      method: "POST",
      headers: headers,
      body: JSON.stringify(body),
      cache: "no-store"
    });
    var data = null;
    try { data = await response.json(); } catch (error) { data = null; }
    if (!response.ok) {
      throw new Error((data && data.detail) || ("HTTP " + response.status));
    }
    return data || {};
  }

  if (ext.runtime && typeof ext.runtime.onConnect === "object" && ext.runtime.onConnect && typeof ext.runtime.onConnect.addListener === "function") {
    ext.runtime.onConnect.addListener(function (port) {
      if (!port || port.name !== "doomfilter-opencv-track") {
        return;
      }
      var sessionId = null;
      function safePost(message) {
        try { port.postMessage(message); } catch (error) { /* port already gone */ }
      }
      function postError(error) {
        safePost({ type: "ERROR", error: String((error && error.message) || error) });
      }
      if (port.onMessage && typeof port.onMessage.addListener === "function") {
        port.onMessage.addListener(function (message) {
          if (!message || typeof message !== "object") return;
          if (message.type === "INIT") {
            callTrackEndpoint("/track-opencv/init", {
              frame_b64: String(message.frame_b64 || ""),
              crop_box: message.crop_box || null
            }).then(function (data) {
              sessionId = data.session_id || sessionId;
              safePost(Object.assign({ type: "INIT_OK" }, data));
            }).catch(postError);
          } else if (message.type === "FRAME") {
            var frameSessionId = message.session_id || sessionId;
            callTrackEndpoint("/track-opencv/update", {
              session_id: frameSessionId || "",
              frame_b64: String(message.frame_b64 || "")
            }).then(function (data) {
              safePost(Object.assign({ type: "BOX", session_id: frameSessionId || null }, data));
            }).catch(postError);
          } else if (message.type === "CLOSE") {
            var closeSessionId = message.session_id || sessionId;
            sessionId = null;
            if (closeSessionId) {
              callTrackEndpoint("/track-opencv/close", { session_id: closeSessionId })
                .then(function () { safePost({ type: "CLOSED", session_id: closeSessionId }); })
                .catch(function () {});
            }
          }
        });
      }
      if (port.onDisconnect && typeof port.onDisconnect.addListener === "function") {
        port.onDisconnect.addListener(function () {
          if (sessionId) {
            var orphanSessionId = sessionId;
            sessionId = null;
            callTrackEndpoint("/track-opencv/close", { session_id: orphanSessionId }).catch(function () {});
          }
        });
      }
    });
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
    // Rescan hygiene: drop the previous timeline/markers/HUD cards on the
    // tab before this scan arms anything new (no stale higher-id markers).
    notifyTab(tabId, {
      type: "DOOMFILTER_CLEAR_TIMELINE",
      videoId: videoIdFromUrl(url || "")
    });
    var heartbeatTimer = null;

    // MV3 keepalive: Chrome terminates idle service workers after ~30s even
    // mid-fetch. A storage write every 20s during streaming resets the idle
    // timer; cleared in finally when the stream ends.
    var lastByteAt = Date.now();
    var stalled = false;
    function beatHeartbeat() {
      try {
        // Stall detector: no NDJSON byte for 90s while still marked active
        // means the backend stream wedged — abort so the popup gets an
        // honest error instead of an eternal spinner.
        if (!stalled && Date.now() - lastByteAt > 90000 && activeScans.get(tabId) === controller) {
          stalled = true;
          try { controller.abort(); } catch (error) {}
        }
        var store = sessionStorage();
        if (store && typeof store.set === "function") {
          var record = { _doomfilterHeartbeat: Date.now() };
          // Keep the scan record's updatedAt fresh (only while this
          // controller is genuinely active) so the popup's 120s orphan
          // guard never misclassifies a healthy long scan as dead.
          if (activeScans.get(tabId) === controller) {
            state.updatedAt = Date.now();
            record[scanKey(tabId)] = state;
          }
          var pending = store.set(record);
          if (pending && typeof pending.catch === "function") {
            pending.catch(function () {});
          }
        } else if (ext.runtime && typeof ext.runtime.getPlatformInfo === "function") {
          ext.runtime.getPlatformInfo(function () {});
        }
      } catch (error) {}
    }

    var state = {
      tabId: tabId,
      url: url,
      status: "running",
      part: 0,
      totalParts: 0,
      armed: 0,
      totalTriggers: 0,
      triggers: [],
      steps: [],
      firstTriggerSec: null,
      deepfakeAnalysis: null,
      detail: "",
      startedAt: Date.now(),
      updatedAt: Date.now()
    };
    await persistScan(state, controller);
    notifyProgress();

    function notifyProgress() {
      // Live progress for the subtle on-video scan pill (content script).
      // Sent on every state change, even with the popup closed; persisted
      // state remains the popup's source of truth on reopen.
      notifyTab(tabId, {
        type: "DOOMFILTER_SCAN_PROGRESS",
        videoId: videoIdFromUrl(url),
        scan: {
          status: state.status,
          steps: state.steps.slice(),
          armed: state.armed,
          part: state.part,
          totalParts: state.totalParts,
          totalTriggers: state.totalTriggers,
          startedAt: state.startedAt,
          url: state.url
        }
      });
    }

    function noteTrigger(trigger) {
      state.armed += 1;
      state.triggers.push(trigger);
      var sec = Number(trigger && trigger.trigger_sec);
      if (Number.isFinite(sec) && (state.firstTriggerSec === null || sec < state.firstTriggerSec)) {
        state.firstTriggerSec = sec;
      }
    }

    try {
      console.log("[DoomFilter] scan transport: background", url);
      var headers = { "Content-Type": "application/json" };
      if (request.apiKey) headers["X-API-Key"] = request.apiKey;
      var streamBody = { url: url };
      if (typeof request.video_title === "string" && request.video_title.trim()) {
        streamBody.video_title = request.video_title.trim().slice(0, 300);
      }
      if (Array.isArray(request.transcript_segments) && request.transcript_segments.length >= 3) {
        streamBody.transcript_segments = request.transcript_segments;
      }
      if (request.transcript_source) {
        streamBody.transcript_source = String(request.transcript_source);
      }
      if (typeof request.transcript_hint_debug === "string" && request.transcript_hint_debug.trim()) {
        streamBody.transcript_hint_debug = request.transcript_hint_debug.trim().slice(0, 300);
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
      beatHeartbeat();
      heartbeatTimer = setInterval(beatHeartbeat, 20000);
      var decoder = new TextDecoder();
      var buffer = "";
      var sawDone = false;
      for (;;) {
        var chunk = await reader.read();
        if (chunk.done) break;
        lastByteAt = Date.now();
        buffer += decoder.decode(chunk.value, { stream: true });
        var newlineAt;
        while ((newlineAt = buffer.indexOf("\n")) >= 0) {
          var line = buffer.slice(0, newlineAt).trim();
          buffer = buffer.slice(newlineAt + 1);
          if (!line) continue;
          var event;
          try { event = JSON.parse(line); } catch (error) { continue; }
          if (event.type === "step") {
            var stepId = String(event.step_id || "");
            var stepEntry = {
              step_id: stepId,
              status: String(event.status || "done"),
              message: String(event.message || ""),
              elapsed_sec: Number(event.elapsed_sec) || 0
            };
            var foundStep = -1;
            for (var stepIdx = 0; stepIdx < state.steps.length; stepIdx += 1) {
              if (String(state.steps[stepIdx].step_id || "") === stepId && stepId) {
                foundStep = stepIdx;
                break;
              }
            }
            if (foundStep >= 0) {
              state.steps[foundStep] = stepEntry;
            } else {
              state.steps.push(stepEntry);
              if (state.steps.length > 25) {
                state.steps.shift();
              }
            }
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
              videoId: videoIdFromUrl(url),
              part: state.part,
              totalParts: state.totalParts
            });
          } else if (event.type === "forensics_ready") {
            state.deepfakeAnalysis = event.deepfake_analysis || null;
            if (event.deepfake_trigger) {
              noteTrigger(event.deepfake_trigger);
              notifyTab(tabId, { type: "DOOMFILTER_APPEND_TRIGGERS", triggers: [event.deepfake_trigger], videoId: videoIdFromUrl(url) });
            }
          } else if (event.type === "done") {
            state.totalTriggers = Number(event.total_triggers) || state.armed;
            state.status = "complete";
            sawDone = true;
          } else if (event.type === "error") {
            state.status = "error";
            state.detail = String(event.detail || "Scan failed.");
          }
          state.updatedAt = Date.now();
          notifyProgress();
          await persistScan(state, controller);
          if (state.status === "error") break;
        }
        if (state.status === "error") break;
      }
      if (!sawDone && state.status === "running") {
        state.status = "error";
        state.detail = "Stream ended unexpectedly. Try scanning again.";
      }
    } catch (error) {
      if (stalled) {
        state.status = "error";
        state.detail = "Backend stream stalled — no data for 90s. Try scanning again.";
      } else if (error && error.name === "AbortError") {
        if (activeScans.get(tabId) !== controller) {
          // Superseded by a newer scan for this tab: stay silent (persistScan
          // is generation-guarded) instead of flashing "Scan cancelled."
          state.status = "superseded";
          state.detail = "";
        } else {
          state.status = "error";
          state.detail = "Scan cancelled.";
        }
      } else {
        state.status = "error";
        state.detail = error && error.message ? String(error.message) : "Backend offline. Start it with: cd backend && python main.py";
      }
    } finally {
      if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
      }
      state.totalTriggers = state.totalTriggers || state.armed;
      state.updatedAt = Date.now();
      await persistScan(state, controller);
      if (activeScans.get(tabId) === controller) activeScans.delete(tabId);
    }
    return state;
  }

  // ---------------------------------------------------------------------------
  // Standalone deepfake scan: owned by this worker (like the fact-check
  // stream) so closing the popup cannot abort it. The result is persisted
  // in session storage for the popup to render on reopen, and any overlay
  // trigger is forwarded straight to the tab's content script.
  // ---------------------------------------------------------------------------

  var activeDeepfakes = new Map(); // tabId -> AbortController
  var DEEPFAKE_TIMEOUT_MS = 15 * 60 * 1000;

  function deepfakeKey(tabId) {
    return "doomfilterDeepfake_" + tabId;
  }

  async function persistDeepfake(state, controller) {
    if (controller && state && state.tabId && activeDeepfakes.get(state.tabId) !== controller) {
      return;
    }
    var store = sessionStorage();
    if (!store || !state) return;
    try {
      var record = {};
      record[deepfakeKey(state.tabId)] = state;
      await store.set(record);
    } catch (error) {
      /* storage is best-effort; the fetch continues regardless */
    }
  }

  async function readDeepfakeState(tabId) {
    var store = sessionStorage();
    if (!store) return null;
    try {
      var key = deepfakeKey(tabId);
      var defaults = {};
      defaults[key] = null;
      var stored = await store.get(defaults);
      var state = stored && stored[key];
      return state && state.tabId === tabId ? state : null;
    } catch (error) {
      return null;
    }
  }

  function formatScanClock(seconds) {
    var total = Math.max(0, Math.floor(Number(seconds) || 0));
    return Math.floor(total / 60) + ":" + String(total % 60).padStart(2, "0");
  }

  function notifyDeepfakeProgress(tabId, status, message, startedAt, url) {
    if (!tabId) return;
    notifyTab(tabId, {
      type: "DOOMFILTER_SCAN_PROGRESS",
      videoId: videoIdFromUrl(url || ""),
      scan: {
        status: status,
        videoId: videoIdFromUrl(url || ""),
        startedAt: startedAt || Date.now(),
        armed: 0,
        steps: [{
          step_id: "deepfake",
          status: status === "running" ? "running" : "done",
          message: message,
          elapsed_sec: 0
        }]
      }
    });
  }

  async function readDeepfakeStream(response, state, tabId, url) {
    var reader = response.body.getReader();
    var decoder = new TextDecoder();
    var buffer = "";
    var collectedSteps = [];
    state.steps = collectedSteps;
    async function handleLine(line) {
      var event = null;
      try { event = JSON.parse(line); } catch (error) { return null; }
      if (!event || typeof event !== "object") return null;
      if (event.type === "step") {
        var step = {
          step_id: String(event.step_id || ""),
          status: String(event.status || "running"),
          message: String(event.message || ""),
          elapsed_sec: Number(event.elapsed_sec) || 0
        };
        // Structured fields (model/score/latency/face_boxes) ride along so
        // the content HUD renders live telemetry without parsing prose.
        if (event.model !== null && typeof event.model !== "undefined") step.model = String(event.model);
        if (typeof event.score === "number") step.score = event.score;
        if (event.model_status) step.model_status = String(event.model_status);
        if (typeof event.latency_ms === "number") step.latency_ms = event.latency_ms;
        if (Array.isArray(event.face_boxes)) step.face_boxes = event.face_boxes;
        collectedSteps.push(step);
        if (collectedSteps.length > 40) collectedSteps.splice(0, collectedSteps.length - 40);
        state.updatedAt = Date.now();
        persistDeepfake(state, null).catch(function () {});
        notifyTab(tabId, {
          type: "DOOMFILTER_SCAN_PROGRESS",
          videoId: videoIdFromUrl(url || ""),
          scan: {
            status: "running",
            videoId: videoIdFromUrl(url || ""),
            startedAt: state.startedAt,
            armed: 0,
            steps: collectedSteps.slice()
          }
        });
        return null;
      }
      if (event.type === "result") return event.payload || null;
      if (event.type === "error") throw new Error(String(event.detail || "Deepfake stream failed."));
      return null;
    }
    while (true) {
      var chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      var newlineIndex = 0;
      while ((newlineIndex = buffer.indexOf("\n")) !== -1) {
        var line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);
        if (!line) continue;
        var payload = await handleLine(line);
        if (payload) return payload;
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      var tailPayload = await handleLine(buffer.trim());
      if (tailPayload) return tailPayload;
    }
    return null;
  }

  async function startDeepfakeScan(request) {
    var tabId = request.tabId;
    if (tabId === undefined || tabId === null) tabId = request.senderTabId;
    if (tabId === undefined || tabId === null) tabId = request.tabIdFromSender;
    var url = String(request.url || (request.payload && request.payload.url) || "");
    var payload = request.payload && typeof request.payload === "object" ? request.payload : { url: url };
    if (activeDeepfakes.has(tabId)) {
      try { activeDeepfakes.get(tabId).abort(); } catch (error) {}
    }
    var controller = new AbortController();
    activeDeepfakes.set(tabId, controller);
    var heartbeatTimer = null;
    var timeoutTimer = null;
    var state = {
      tabId: tabId,
      url: url,
      status: "running",
      data: null,
      error: "",
      startedAt: Date.now(),
      updatedAt: Date.now()
    };
    await persistDeepfake(state, controller);
    var progressMessage = "Analyzing deepfake frames\u2026";
    if (payload && payload.start_sec !== undefined && payload.start_sec !== null && payload.end_sec !== undefined && payload.end_sec !== null) {
      progressMessage = "Analyzing ROI frames (" + formatScanClock(payload.start_sec) + "\u2013" + formatScanClock(payload.end_sec) + ")\u2026";
    }
    notifyDeepfakeProgress(tabId, "running", progressMessage, state.startedAt, url);
    try {
      // MV3 keepalive: periodic storage writes reset the idle timer while
      // the (non-streaming) fetch is outstanding. No stall abort here:
      // deepfake responses legitimately have no bytes until completion.
      heartbeatTimer = setInterval(function () {
        if (activeDeepfakes.get(tabId) === controller) {
          state.updatedAt = Date.now();
          persistDeepfake(state, controller).catch(function () {});
        }
      }, 20000);
      timeoutTimer = setTimeout(function () {
        try { controller.abort(); } catch (error) {}
      }, DEEPFAKE_TIMEOUT_MS);
      var headers = { "Content-Type": "application/json" };
      var apiKey = request.apiKey || "";
      if (!apiKey) {
        try {
          var storedKey = await ext.storage.local.get({ doomfilterApiKey: "" });
          apiKey = (storedKey && storedKey.doomfilterApiKey) || "";
        } catch (error) { apiKey = ""; }
      }
      if (apiKey) headers["X-API-Key"] = String(apiKey);
      var data = null;
      var streamResponse = await fetch(BACKEND_URL + "/analyze-deepfake/stream", {
        method: "POST",
        headers: headers,
        body: JSON.stringify(payload),
        signal: controller.signal,
        cache: "no-store"
      });
      if (streamResponse.ok && streamResponse.body && typeof streamResponse.body.getReader === "function") {
        data = await readDeepfakeStream(streamResponse, state, tabId, url);
      } else if (streamResponse.ok) {
        try { data = await streamResponse.json(); } catch (error) { data = null; }
      }
      if (!data || typeof data !== "object") {
        // Backward-compatible JSON endpoint fallback (older backends, or a
        // stream that ended without a result event).
        var response = await fetch(BACKEND_URL + "/analyze-deepfake", {
          method: "POST",
          headers: headers,
          body: JSON.stringify(payload),
          signal: controller.signal,
          cache: "no-store"
        });
        try { data = await response.json(); } catch (error) { data = null; }
        if (!response.ok || !data || typeof data !== "object") {
          var detail = data && data.detail ? String(data.detail) : "Backend returned HTTP " + response.status + ".";
          throw new Error(detail);
        }
      }
      state.status = "complete";
      state.data = data;
      state.updatedAt = Date.now();
      await persistDeepfake(state, controller);
      var triggers = Array.isArray(data.triggers) ? data.triggers : [];
      if (triggers.length) {
        notifyTab(tabId, {
          type: "DOOMFILTER_APPEND_TRIGGERS",
          triggers: triggers,
          deepfake_analysis: data.deepfake_analysis || null,
          videoId: videoIdFromUrl(url)
        });
      }
      notifyDeepfakeProgress(tabId, "complete", "Deepfake scan complete", state.startedAt, url);
      notifyTab(tabId, {
        type: "DOOMFILTER_DEEPFAKE_RESULT",
        videoId: videoIdFromUrl(url),
        url: url,
        deepfake_analysis: data.deepfake_analysis || null,
        triggers: triggers
      });
    } catch (error) {
      if (error && error.name === "AbortError") {
        if (activeDeepfakes.get(tabId) !== controller) {
          state.status = "superseded";
          state.error = "";
        } else {
          state.status = "error";
          state.error = "Deepfake scan cancelled.";
        }
      } else {
        state.status = "error";
        state.error = error && error.message ? String(error.message) : "Can't reach the DoomFilter backend.";
      }
      state.updatedAt = Date.now();
      notifyDeepfakeProgress(tabId, "complete", "Deepfake scan finished", state.startedAt, url);
    } finally {
      if (heartbeatTimer) clearInterval(heartbeatTimer);
      if (timeoutTimer) clearTimeout(timeoutTimer);
      await persistDeepfake(state, controller);
      if (activeDeepfakes.get(tabId) === controller) activeDeepfakes.delete(tabId);
    }
    return state;
  }

  ext.runtime.onMessage.addListener(function (message, sender, sendResponse) {
    if (!message || typeof message !== "object") return false;
    if (message.type === "DOOMFILTER_CAPTURE_TAB_SHOT") {
      var shotWindowId = (sender && sender.tab && typeof sender.tab.windowId === "number")
        ? sender.tab.windowId
        : (typeof message.windowId === "number" ? message.windowId : null);
      if (!ext.tabs || typeof ext.tabs.captureVisibleTab !== "function" || shotWindowId === null) {
        sendResponse({ ok: false, error: "capture-unavailable" });
        return false;
      }
      ext.tabs.captureVisibleTab(shotWindowId, { format: "jpeg", quality: 82 }).then(function (dataUrl) {
        sendResponse({ ok: Boolean(dataUrl), dataUrl: dataUrl || null });
      }, function (error) {
        sendResponse({ ok: false, error: error && error.message ? error.message : String(error) });
      });
      return true;
    }
    if (message.type === "DOOMFILTER_DEEPFAKE_SCAN") {
      var scanTabId = message.tabId ?? (sender && sender.tab ? sender.tab.id : undefined);
      var scanRequest = Object.assign({}, message, { tabId: scanTabId });
      startDeepfakeScan(scanRequest).then(function (state) {
        sendResponse({
          ok: state.status === "complete",
          data: state.data || null,
          error: state.status === "complete" ? null : (state.error || "Deepfake scan failed."),
          errorCode: state.status === "complete" ? null : "bad_response"
        });
      }, function (error) {
        sendResponse({ ok: false, data: null, error: String((error && error.message) || error), errorCode: "bad_response" });
      });
      return true;
    }
    if (message.type === "DOOMFILTER_GET_DEEPFAKE_STATE") {
      readDeepfakeState(message.tabId).then(function (state) {
        sendResponse({ ok: true, state: state });
      }, function () { sendResponse({ ok: true, state: null }); });
      return true;
    }
    if (message.type === "DOOMFILTER_CANCEL_DEEPFAKE") {
      var deepfakeController = activeDeepfakes.get(message.tabId);
      if (deepfakeController) { try { deepfakeController.abort(); } catch (error) {} }
      sendResponse({ ok: true });
      return false;
    }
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

  // ---------------------------------------------------------------------------
  // Right-click superpowers: fact-check selected text / check image deepfake.
  // Grafted onto the streaming worker. The click handler is registered at top
  // level so the MV3 worker wakes reliably; an instant loading toast replaces
  // itself with the verdict (or a clean error) when the backend responds.
  // ---------------------------------------------------------------------------

  // NOTE: this function is serialized and injected into the page via
  // scripting.executeScript({ func }) -- it must stay fully self-contained
  // (page globals only, DOM construction via createElement/textContent,
  // zero HTML-string sinks so Trusted Types policies accept it).
  function showToastInPage(title, body, verdict, withLightning) {
    var existing = document.getElementById("doomfilter-toast");
    if (existing) existing.remove();

    if (withLightning) {
      var existingFx = document.getElementById("doomfilter-page-lightning");
      if (existingFx) existingFx.remove();
      var fx = document.createElement("div");
      fx.id = "doomfilter-page-lightning";
      Object.assign(fx.style, {
        position: "fixed",
        inset: "0",
        zIndex: "2147483646",
        pointerEvents: "none",
        background:
          "radial-gradient(circle at 80% 15%, rgba(34, 197, 94, 0.30), rgba(7, 9, 11, 0.55) 65%)",
        transition: "opacity 0.5s ease-out",
        opacity: "1"
      });
      var svgNS = "http://www.w3.org/2000/svg";
      var svg = document.createElementNS(svgNS, "svg");
      svg.setAttribute("viewBox", "0 0 100 100");
      svg.setAttribute("preserveAspectRatio", "none");
      Object.assign(svg.style, {
        width: "100%",
        height: "100%",
        filter: "drop-shadow(0 0 12px #22c55e)"
      });
      var path = document.createElementNS(svgNS, "path");
      path.setAttribute("d", "M78 0 L68 28 L77 32 L62 68 L71 72 L55 100");
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", "#22c55e");
      path.setAttribute("stroke-width", "0.8");
      svg.appendChild(path);
      fx.appendChild(svg);
      document.body.appendChild(fx);
      setTimeout(function () {
        fx.style.opacity = "0";
        setTimeout(function () { fx.remove(); }, 550);
      }, 1500);
    }

    var verdictUpper = String(verdict || "").toUpperCase();
    var isDanger =
      verdictUpper === "FALSE" || verdictUpper === "MISLEADING" ||
      verdictUpper === "OUT_OF_CONTEXT" || verdictUpper === "DEEPFAKE_DETECTED" ||
      verdictUpper === "SUSPICIOUS_MANIPULATION" || verdictUpper === "ERROR";
    var isSafe = verdictUpper === "VERIFIED" || verdictUpper === "AUTHENTIC";

    var toast = document.createElement("div");
    toast.id = "doomfilter-toast";
    Object.assign(toast.style, {
      position: "fixed",
      top: "18px",
      right: "18px",
      zIndex: "2147483647",
      maxWidth: "390px",
      padding: "14px 16px",
      borderRadius: "12px",
      background: "rgba(7, 9, 11, 0.94)",
      color: "#F5F5F7",
      fontFamily: "system-ui, -apple-system, sans-serif",
      fontSize: "13px",
      lineHeight: "1.45",
      boxShadow: "0 0 28px rgba(34, 197, 94, 0.22), 0 12px 32px rgba(0, 0, 0, 0.65)",
      border: isDanger ? "1px solid rgba(225, 29, 72, 0.55)" : "1px solid rgba(34, 197, 94, 0.5)"
    });

    var header = document.createElement("div");
    header.style.display = "flex";
    header.style.justifyContent = "space-between";
    header.style.alignItems = "center";
    header.style.marginBottom = "6px";

    var titleEl = document.createElement("strong");
    titleEl.textContent = verdict ? title + " \u00b7 " + verdict : title;
    titleEl.style.fontSize = "13px";
    titleEl.style.letterSpacing = "0.04em";
    titleEl.style.color = isDanger ? "#FB7185" : isSafe ? "#22c55e" : "#F5F5F7";

    var closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.textContent = "\u00d7";
    closeBtn.setAttribute("aria-label", "Dismiss");
    Object.assign(closeBtn.style, {
      background: "transparent",
      border: "none",
      color: "rgba(245, 245, 247, 0.55)",
      fontSize: "18px",
      cursor: "pointer",
      padding: "0 4px"
    });
    closeBtn.addEventListener("click", function () { toast.remove(); });

    header.appendChild(titleEl);
    header.appendChild(closeBtn);

    var bodyEl = document.createElement("div");
    bodyEl.textContent = body;
    bodyEl.style.whiteSpace = "pre-wrap";

    toast.appendChild(header);
    toast.appendChild(bodyEl);
    document.body.appendChild(toast);
  }

  function renderToast(tabId, title, body, verdict, withLightning) {
    if (!tabId || !ext.scripting || typeof ext.scripting.executeScript !== "function") {
      return Promise.resolve();
    }
    return ext.scripting
      .executeScript({
        target: { tabId: tabId },
        func: showToastInPage,
        args: [title, body, verdict || "", Boolean(withLightning)]
      })
      .catch(function () {});
  }

  async function backendApiKey() {
    try {
      if (ext.storage && ext.storage.local) {
        var stored = await ext.storage.local.get({ doomfilterApiKey: "" });
        return String((stored && stored.doomfilterApiKey) || "").trim();
      }
    } catch (error) {}
    return "";
  }

  async function postAnalyzeJson(path, payload) {
    var headers = { "Content-Type": "application/json" };
    var key = await backendApiKey();
    if (key) headers["X-API-Key"] = key;
    return fetch(BACKEND_URL + path, {
      method: "POST",
      headers: headers,
      body: JSON.stringify(payload)
    });
  }

  async function handleTextCheck(tabId, selectionText) {
    try {
      var text = typeof selectionText === "string" ? selectionText.slice(0, 11800) : selectionText;
      var resp = await postAnalyzeJson("/analyze-text", { text: text });
      var data = await resp.json().catch(function () { return {}; });
      if (!resp.ok) {
        renderToast(tabId, "DoomFilter Error", data.detail || "Request failed.", "ERROR", false);
        return;
      }
      var claims = Array.isArray(data.claims) ? data.claims : [];
      if (!claims.length) {
        renderToast(tabId, "DoomFilter", "No verifiable factual claims found in selection.", "", true);
        return;
      }
      var summary = claims
        .slice(0, 3)
        .map(function (c) { return "[" + (c.verdict || "INFO") + "] " + c.claim + "\n" + c.explanation; })
        .join("\n\n");
      renderToast(tabId, "DoomFilter \u00b7 Text", summary, claims[0].verdict || "", true);
    } catch (error) {
      renderToast(tabId, "DoomFilter Error", "Backend unreachable at " + BACKEND_URL + ".", "ERROR", false);
    }
  }

  async function handleImageCheck(tabId, srcUrl) {
    var payload = null;
    if (srcUrl.indexOf("data:image/") === 0 && srcUrl.indexOf(";base64,") !== -1) {
      payload = { image_base64: srcUrl.slice(srcUrl.indexOf(";base64,") + ";base64,".length) };
    } else if (srcUrl.indexOf("http://") === 0 || srcUrl.indexOf("https://") === 0) {
      payload = { image_url: srcUrl };
    }
    if (!payload) {
      var why = srcUrl.indexOf("blob:") === 0
        ? "blob: image URLs can't be fetched by the backend. Try right-clicking the image where it is rendered on the page."
        : "This image URL can't be fetched by the backend.";
      renderToast(tabId, "DoomFilter \u00b7 Image", why, "ERROR", false);
      return;
    }
    try {
      var resp = await postAnalyzeJson("/analyze-image", payload);
      var data = await resp.json().catch(function () { return {}; });
      if (!resp.ok) {
        renderToast(tabId, "DoomFilter Error", data.detail || "Image analysis failed.", "ERROR", false);
        return;
      }
      var df = data.deepfake_analysis || {};
      function pct(value) {
        return typeof value === "number" ? Math.round(value * 100) + "%" : "N/A";
      }
      var lines = ["Score: " + pct(df.deepfake_score) + " (ViT: " + pct(df.visual_vit_prob) + ", FFT: " + pct(df.fft_artifact_score) + ")"];
      if (typeof df.ai_generated_score === "number") {
        lines.push("AI-generated: " + pct(df.ai_generated_score));
      }
      if (typeof df.face_swap_score === "number") {
        lines.push("Face-swap: " + pct(df.face_swap_score));
      }
      if (df.provenance && df.provenance.generative_found) {
        lines.push("Metadata: C2PA generative credentials found");
      } else if (df.provenance && df.provenance.c2pa_present) {
        lines.push("Metadata: C2PA present (camera/generic)");
      }
      if (Array.isArray(df.forensic_tags) && df.forensic_tags.length) {
        lines.push("Tags: " + df.forensic_tags.join(" \u00b7 "));
      }
      if (df.plain_reason) {
        lines.push(df.plain_reason);
      }
      lines.push("Status: " + (df.status || "UNKNOWN"));
      var msg = lines.join("\n");
      renderToast(tabId, "DoomFilter \u00b7 Image", msg, df.verdict || "UNKNOWN", true);
    } catch (error) {
      renderToast(tabId, "DoomFilter Error", "Backend unreachable at " + BACKEND_URL + ".", "ERROR", false);
    }
  }

  function registerContextMenus() {
    if (!ext.contextMenus || typeof ext.contextMenus.create !== "function") {
      return;
    }
    function createMenus() {
      try {
        ext.contextMenus.create({
          id: "doomfilter-factcheck-text",
          title: "DoomFilter: Fact-Check Selected Text",
          contexts: ["selection"]
        });
        ext.contextMenus.create({
          id: "doomfilter-deepfake-image",
          title: "DoomFilter: Check Image for Deepfake",
          contexts: ["image"]
        });
      } catch (error) {
        /* duplicate IDs or unsupported context: menus are best-effort */
      }
    }
    try {
      var removed = null;
      if (typeof ext.contextMenus.removeAll === "function") {
        removed = ext.contextMenus.removeAll();
      }
      if (removed && typeof removed.then === "function") {
        removed.then(createMenus, createMenus);
      } else {
        createMenus();
      }
    } catch (error) {
      createMenus();
    }
  }

  if (ext.runtime && typeof ext.runtime.onInstalled === "object" && ext.runtime.onInstalled.addListener) {
    ext.runtime.onInstalled.addListener(function () {
      registerContextMenus();
    });
  }
  if (ext.runtime && ext.runtime.onStartup && typeof ext.runtime.onStartup.addListener === "function") {
    ext.runtime.onStartup.addListener(function () {
      registerContextMenus();
    });
  }
  if (
    ext.contextMenus &&
    ext.contextMenus.onClicked &&
    typeof ext.contextMenus.onClicked.addListener === "function"
  ) {
    ext.contextMenus.onClicked.addListener(function (info, tab) {
      var tabId = tab && tab.id;
      if (!tabId || !info) return;
      if (info.menuItemId === "doomfilter-factcheck-text" && info.selectionText) {
        renderToast(tabId, "DoomFilter \u00b7 Analyzing selection...", "Running live web search & fact-check...", "", false);
        handleTextCheck(tabId, info.selectionText);
      } else if (info.menuItemId === "doomfilter-deepfake-image" && info.srcUrl) {
        renderToast(tabId, "DoomFilter \u00b7 Scanning image...", "Analyzing image for AI-generated / deepfake artifacts...", "", false);
        handleImageCheck(tabId, info.srcUrl);
      }
    });
  }
})();
