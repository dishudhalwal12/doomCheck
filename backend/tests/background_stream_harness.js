/* Node harness for extension/background.js streaming worker.
 *
 * Loads the real background.js in a vm with fake chrome APIs + a stubbed
 * fetch returning NDJSON chunks split mid-line. Asserts part_ready appends
 * are broadcast to the tab in order, forensics trigger is appended, and
 * session state ends complete.
 * Run directly: node backend/tests/background_stream_harness.js
 */
"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const REPO_ROOT = path.resolve(__dirname, "..", "..");

function fail(message) {
  console.error("FAIL:", message);
  process.exit(1);
}

let messageListener = null;
let installedListener = null;
let menuClickListener = null;
const sentToTab = [];
const sessionStore = new Map();
const persistLog = [];
const createdMenus = [];
const executedScripts = [];
let menuRemoveAllCalls = 0;

const chromeFake = {
  runtime: {
    onMessage: {
      addListener: (fn) => { messageListener = fn; }
    },
    onInstalled: {
      addListener: (fn) => { installedListener = fn; }
    },
    onStartup: {
      addListener: () => {}
    }
  },
  contextMenus: {
    create: (spec) => { createdMenus.push(spec); },
    removeAll: async () => { menuRemoveAllCalls += 1; createdMenus.length = 0; },
    onClicked: {
      addListener: (fn) => { menuClickListener = fn; }
    }
  },
  scripting: {
    executeScript: async (call) => { executedScripts.push(call); }
  },
  storage: {
    session: {
      get: async (defaults) => {
        const out = Object.assign({}, defaults);
        for (const key of Object.keys(defaults)) {
          if (sessionStore.has(key)) out[key] = sessionStore.get(key);
        }
        return out;
      },
      set: async (items) => {
        for (const k of Object.keys(items || {})) {
          if (k.startsWith("doomfilterScan") && items[k]) {
            persistLog.push(JSON.parse(JSON.stringify(items[k])));
          }
        }
        for (const [k, v] of Object.entries(items)) sessionStore.set(k, v);
      }
    },
    local: {
      get: async () => ({}),
      set: async () => {}
    }
  },
  tabs: {
    sendMessage: async (tabId, message) => { sentToTab.push({ tabId, message }); }
  }
};

const lines = [
  JSON.stringify({ type: "step", step_id: "transcript", status: "running", message: "Receiving browser subtitles\u2026", elapsed_sec: 0.1 }),
  JSON.stringify({ type: "step", step_id: "transcript", status: "done", message: "\u2713 Transcript ready (310 segments \u00B7 16m 44s via browser)", elapsed_sec: 0.3 }),
  JSON.stringify({ type: "meta", total_parts: 2, duration_sec: 300, transcript_source: "captions" }),
  JSON.stringify({ type: "part_ready", part: 1, total_parts: 2, triggers: [{ id: "claim_1", trigger_sec: 10, verdict: "FALSE", headline: "First", kind: "factcheck" }] }),
  JSON.stringify({ type: "part_ready", part: 2, total_parts: 2, triggers: [{ id: "claim_2", trigger_sec: 120, verdict: "VERIFIED", headline: "Second", kind: "factcheck" }] }),
  JSON.stringify({ type: "forensics_ready", deepfake_analysis: { status: "COMPLETED", verdict: "DEEPFAKE_DETECTED", frames_analyzed: 8 }, deepfake_trigger: { id: "claim_3", trigger_sec: 119, verdict: "FALSE", headline: "Deepfake", kind: "deepfake" } }),
  JSON.stringify({ type: "done", total_triggers: 3 })
];
// Split mid-line to exercise buffering in background.js.
const joined = lines.join("\n") + "\n";
const cut = Math.floor(joined.length / 3);
const chunks = [joined.slice(0, cut), joined.slice(cut)];
const encoder = new TextEncoder();

let lastFetchBody = null;
let streamCallCount = 0;
const contextFetches = [];
async function fakeFetch(url, options) {
  const urlText = String(url);
  if (urlText.endsWith("/analyze-text") || urlText.endsWith("/analyze-image")) {
    contextFetches.push({ url: urlText, body: JSON.parse(options.body) });
    const payload = urlText.endsWith("/analyze-text")
      ? { claims: [{ verdict: "FALSE", claim: "c", explanation: "e" }], total_claims: 1 }
      : { deepfake_analysis: { status: "COMPLETED", verdict: "AUTHENTIC", deepfake_score: 0.1 } };
    return { ok: true, status: 200, json: async () => payload };
  }
  if (!urlText.endsWith("/analyze/stream")) throw new Error("unexpected url " + url);
  if (!options.headers["X-API-Key"]) throw new Error("missing api key header");
  lastFetchBody = JSON.parse(options.body);
  streamCallCount += 1;
  if (streamCallCount === 2) {
    // Supersede scenario: this stream hangs until aborted.
    return {
      ok: true,
      status: 200,
      body: {
        getReader: () => ({
          read: () => new Promise((resolve, reject) => {
            const onAbort = () => { const e = new Error("aborted"); e.name = "AbortError"; reject(e); };
            if (options.signal && options.signal.addEventListener) {
              if (options.signal.aborted) onAbort();
              else options.signal.addEventListener("abort", onAbort, { once: true });
            }
          })
        })
      }
    };
  }
  let i = 0;
  return {
    ok: true,
    status: 200,
    body: {
      getReader: () => ({
        read: async () => {
          if (i >= chunks.length) return { done: true, value: undefined };
          const value = encoder.encode(chunks[i]);
          i += 1;
          return { done: false, value };
        }
      })
    }
  };
}

const intervalLog = [];
const clearedIntervals = new Set();
function recordingSetInterval(fn, delay) {
  const id = setInterval(fn, delay);
  intervalLog.push({ id, delay });
  return id;
}
function recordingClearInterval(id) {
  clearedIntervals.add(id);
  return clearInterval(id);
}

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  setInterval: recordingSetInterval,
  clearInterval: recordingClearInterval,
  TextDecoder,
  TextEncoder,
  AbortController,
  Map,
  Date,
  JSON,
  fetch: fakeFetch,
  chrome: chromeFake
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

const ctx = vm.createContext(sandbox);
const code = fs.readFileSync(path.join(REPO_ROOT, "extension", "background.js"), "utf8");
vm.runInContext(code, ctx, { filename: "background.js" });

if (typeof messageListener !== "function") fail("background.js did not register a listener");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

(async function main() {
  const responses = [];
  messageListener(
    { type: "DOOMFILTER_START_SCAN", tabId: 7, url: "https://www.youtube.com/watch?v=x", video_title: "Some Video - YouTube", apiKey: "k", transcript_segments: [{ start: 0, end: 2, text: "hint segment one" }, { start: 2, end: 4, text: "hint segment two" }, { start: 4, end: 6, text: "hint segment three" }], transcript_source: "youtube-timedtext" },
    {},
    (r) => responses.push(r)
  );
  if (!responses.length || !responses[0].ok) fail("START_SCAN not acknowledged");

  await sleep(300);
  if (!lastFetchBody) fail("background fetch did not run");
  if (!Array.isArray(lastFetchBody.transcript_segments) || lastFetchBody.transcript_segments.length !== 3) {
    fail("background did not forward transcript hint: " + JSON.stringify(lastFetchBody));
  }
  if (lastFetchBody.transcript_source !== "youtube-timedtext") fail("background did not forward transcript source");
  if (lastFetchBody.video_title !== "Some Video - YouTube") fail("background did not forward video_title: " + JSON.stringify(lastFetchBody));
  if ("force_refresh" in lastFetchBody) fail("background still sends force_refresh: " + JSON.stringify(lastFetchBody));
  const progressMsgs = sentToTab.filter((c) => c.message.type === "DOOMFILTER_SCAN_PROGRESS");
  if (!progressMsgs.length) fail("no DOOMFILTER_SCAN_PROGRESS sent for the on-video pill");
  const appends = sentToTab.filter((c) => c.message.type === "DOOMFILTER_APPEND_TRIGGERS");
  if (appends.length < 3) fail("expected >=3 appends, got " + appends.length + ": " + JSON.stringify(sentToTab));
  if (appends[0].message.triggers[0].id !== "claim_1") fail("first append is not part 1 trigger");
  if (appends[1].message.triggers[0].id !== "claim_2") fail("second append is not part 2 trigger");
  if (appends[2].message.triggers[0].kind !== "deepfake") fail("third append is not deepfake trigger");

  const finalState = sessionStore.get("doomfilterScan_7");
  if (!finalState || finalState.status !== "complete") fail("session state not complete: " + JSON.stringify(finalState));
  if (finalState.totalTriggers !== 3) fail("totalTriggers=" + finalState.totalTriggers);
  if (!Array.isArray(finalState.steps) || !finalState.steps.length) fail("steps not persisted: " + JSON.stringify(finalState.steps));
  const transcriptStep = finalState.steps.find((step) => step.step_id === "transcript");
  if (!transcriptStep || transcriptStep.status !== "done" || !String(transcriptStep.message).includes("310 segments")) {
    fail("transcript step wrong in persisted state: " + JSON.stringify(finalState.steps));
  }
  if ("cached" in finalState) fail("persisted state still carries cached flag");

  const stateResponses = [];
  const keep = messageListener({ type: "DOOMFILTER_GET_SCAN_STATE", tabId: 7 }, {}, (r) => stateResponses.push(r));
  if (keep !== true) fail("GET_SCAN_STATE should return true (async)");
  await sleep(50);
  if (!stateResponses.length || !stateResponses[0].state || stateResponses[0].state.status !== "complete") {
    fail("GET_SCAN_STATE did not return completed state");
  }

  // MV3 keepalive: 20s heartbeat interval started for the stream, an
  // immediate beat landed in session storage, and it was cleared on finish.
  const heartbeat = intervalLog.find((entry) => entry.delay === 20000);
  if (!heartbeat) fail("20s keepalive interval was never started: " + JSON.stringify(intervalLog));
  if (typeof sessionStore.get("_doomfilterHeartbeat") !== "number") {
    fail("immediate heartbeat beat missing from session storage");
  }
  if (!clearedIntervals.has(heartbeat.id)) fail("keepalive interval was not cleared after stream end");

  // Persisted triggers accumulate for the popup Final Conclusion report.
  const persistedIds = (finalState.triggers || []).map((t) => t.id);
  if (JSON.stringify(persistedIds) !== JSON.stringify(["claim_1", "claim_2", "claim_3"])) {
    fail("persisted triggers wrong: " + JSON.stringify(persistedIds));
  }

  // startedAt is stamped once at scan start and stays stable across every
  // persist, so a reopened popup can anchor its elapsed timer to scan start
  // instead of resetting to zero on reattach.
  if (typeof finalState.startedAt !== "number" || !finalState.startedAt) {
    fail("final state missing numeric startedAt: " + JSON.stringify(finalState.startedAt));
  }
  if (!persistLog.length || persistLog[0].startedAt !== finalState.startedAt) {
    fail(
      "startedAt not stable across persists: first=" + (persistLog[0] && persistLog[0].startedAt) +
      " final=" + finalState.startedAt
    );
  }
  if (!persistLog.every((s) => typeof s.startedAt === "number" && s.startedAt === finalState.startedAt)) {
    fail("some persisted state from scan 1 carries a different startedAt");
  }

  // Context menus: removeAll first (duplicate-ID safe), then exactly 2 creates.
  if (typeof installedListener !== "function") fail("onInstalled listener not registered");
  if (typeof menuClickListener !== "function") fail("contextMenus.onClicked listener not registered");
  installedListener();
  await sleep(30);
  if (menuRemoveAllCalls < 1) fail("contextMenus.removeAll was not called before create");
  const menuIds = createdMenus.map((m) => m.id).sort();
  if (JSON.stringify(menuIds) !== JSON.stringify(["doomfilter-deepfake-image", "doomfilter-factcheck-text"])) {
    fail("context menus wrong: " + JSON.stringify(createdMenus));
  }
  installedListener();
  await sleep(30);
  if (createdMenus.length !== 2) fail("re-registering menus duplicated entries: " + createdMenus.length);

  // Instant loading toast on click, then verdict fetch replaces it.
  menuClickListener({ menuItemId: "doomfilter-factcheck-text", selectionText: "The moon is cheese." }, { id: 7 });
  await sleep(30);
  if (!executedScripts.length || executedScripts[0].func !== undefined && typeof executedScripts[0].func !== "function") {
    fail("loading toast was not injected on menu click");
  }
  if (!String(executedScripts[0].args[0]).includes("Analyzing selection")) {
    fail("first toast is not the loading toast: " + JSON.stringify(executedScripts[0].args));
  }
  await sleep(60);
  if (!contextFetches.some((c) => c.url.endsWith("/analyze-text") && c.body.text === "The moon is cheese.")) {
    fail("text menu did not call /analyze-text: " + JSON.stringify(contextFetches));
  }

  // data:image/ base64 right-clicks go to /analyze-image as base64 payload.
  menuClickListener({ menuItemId: "doomfilter-deepfake-image", srcUrl: "data:image/png;base64,QUJD" }, { id: 7 });
  await sleep(80);
  const imgCall = contextFetches.find((c) => c.url.endsWith("/analyze-image"));
  if (!imgCall || imgCall.body.image_base64 !== "QUJD" || imgCall.body.image_url) {
    fail("data:image click did not send image_base64: " + JSON.stringify(contextFetches));
  }

  // blob: URLs never reach the backend and surface a clean error toast.
  const fetchesBefore = contextFetches.length;
  menuClickListener({ menuItemId: "doomfilter-deepfake-image", srcUrl: "blob:https://example.com/xyz" }, { id: 7 });
  await sleep(40);
  if (contextFetches.length !== fetchesBefore) fail("blob: URL unexpectedly reached the backend");
  const lastToast = executedScripts[executedScripts.length - 1];
  if (!String(lastToast.args[1]).includes("blob:")) {
    fail("blob: error toast missing guidance: " + JSON.stringify(lastToast.args));
  }

  // Supersede race: scan A (tab 11) hangs mid-stream; scan B for the same tab
  // aborts A. A's "Scan cancelled." must never overwrite B's persisted state.
  const logMark = persistLog.length;
  messageListener(
    { type: "DOOMFILTER_START_SCAN", tabId: 11, url: "https://www.youtube.com/watch?v=hang", video_title: "Some Video - YouTube", apiKey: "k" },
    {},
    () => {}
  );
  await sleep(80);
  const runningA = sessionStore.get("doomfilterScan_11");
  if (!runningA || runningA.status !== "running" || runningA.tabId !== 11) {
    fail("hanging scan A did not persist running state: " + JSON.stringify(runningA));
  }
  messageListener(
    { type: "DOOMFILTER_START_SCAN", tabId: 11, url: "https://www.youtube.com/watch?v=x", video_title: "Some Video - YouTube", apiKey: "k" },
    {},
    () => {}
  );
  await sleep(400);
  const finalB = sessionStore.get("doomfilterScan_11");
  if (!finalB || finalB.status !== "complete") {
    fail("superseding scan B did not complete cleanly: " + JSON.stringify(finalB));
  }
  if (finalB.detail === "Scan cancelled.") fail("final state is the stale cancellation");
  if (typeof runningA.startedAt !== "number" || typeof finalB.startedAt !== "number") {
    fail("supersede scans missing startedAt: A=" + runningA.startedAt + " B=" + finalB.startedAt);
  }
  if (!(finalB.startedAt >= runningA.startedAt)) {
    fail("scan B startedAt predates scan A: A=" + runningA.startedAt + " B=" + finalB.startedAt);
  }
  const cancelledAfterB = persistLog.slice(logMark).filter((s) => s.detail === "Scan cancelled.");
  if (cancelledAfterB.length) {
    fail("superseded scan A persisted a cancellation over B: " + JSON.stringify(cancelledAfterB));
  }

  console.log("PASS background stream appends parts + forensics and persists state");
  process.exit(0);
})().catch((error) => {
  console.error("FAIL harness error:", error && error.stack ? error.stack : error);
  process.exit(1);
});
