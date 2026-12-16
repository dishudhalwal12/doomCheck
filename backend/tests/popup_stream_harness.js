/* Node harness for extension/popup.js popup-stream transport.
 *
 * Loads the real popup.js in a vm with a fake DOM + chrome APIs. The
 * background worker is absent (runtime.sendMessage START_SCAN gets no
 * receiver), so the popup must stream POST /analyze/stream itself:
 * appends each part_ready + deepfake trigger to the tab live, forwards the
 * collected timedtext hint, and NEVER calls the sync POST /analyze.
 * Run directly: node backend/tests/popup_stream_harness.js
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

class FakeClassList {
  constructor() { this._set = new Set(); }
  add(name) { this._set.add(name); }
  remove(name) { this._set.delete(name); }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) this._set.delete(name); else this._set.add(name);
    } else if (force) { this._set.add(name); } else { this._set.delete(name); }
  }
  contains(name) { return this._set.has(name); }
}

class FakeElement {
  constructor(tag) {
    this.tagName = (tag || "div").toUpperCase();
    this.children = [];
    this.childNodes = this.children;
    this.dataset = {};
    this.style = {};
    this.classList = new FakeClassList();
    this.listeners = {};
    this.attributes = {};
    this._textContent = "";
    Object.defineProperty(this, "textContent", {
      get() { return this._textContent; },
      set(value) { this._textContent = String(value); if (value === "") this.children.length = 0; }
    });
    this.innerHTML = "";
    this.title = "";
    this.value = "";
    this.checked = true;
    this.disabled = false;
    this._queryCache = {};
  }
  querySelector(selector) {
    if (!this._queryCache[selector]) this._queryCache[selector] = new FakeElement("span");
    return this._queryCache[selector];
  }
  querySelectorAll() { return []; }
  addEventListener(type, fn) {
    (this.listeners[type] = this.listeners[type] || []).push(fn);
  }
  dispatch(type) {
    (this.listeners[type] || []).forEach((fn) => fn({ type: type }));
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name]; }
  appendChild(child) { this.children.push(child); return child; }
  remove() {}
  focus() {}
}

const elementsById = new Map();
function elementById(id) {
  if (!elementsById.has(id)) elementsById.set(id, new FakeElement("div"));
  return elementsById.get(id);
}

const documentFake = {
  readyState: "complete",
  getElementById: elementById,
  querySelector: (selector) => new FakeElement("div"),
  querySelectorAll: () => [],
  createElement: (tag) => new FakeElement(tag),
  addEventListener: () => {},
  body: new FakeElement("body"),
  head: new FakeElement("head")
};

const sentToTab = [];
const runtimeMessages = [];
const streamCalls = [];
const syncAnalyzeCalls = [];
const consoleLogs = [];

const NAV_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s";
const chromeFake = {
  runtime: {
    onMessage: { addListener: () => {} },
    sendMessage: async (message) => {
      runtimeMessages.push(message);
      // No background worker registered (unpacked source build): START_SCAN
      // gets no receiver, forcing the popup-stream path.
      return undefined;
    }
  },
  storage: {
    local: {
      get: async (defaults) => Object.assign({}, defaults, {
        autoPauseVoice: true,
        doomfilterApiKey: ""
      }),
      set: async () => {}
    },
    onChanged: { addListener: () => {} }
  },
  tabs: {
    query: async () => [{ id: 7, url: NAV_URL, title: "Big Claim Video - YouTube" }],
    sendMessage: async (tabId, message) => {
      sentToTab.push({ tabId: tabId, message: message });
      if (message.type === "DOOMFILTER_PING") return { ok: true };
      if (message.type === "DOOMFILTER_APPEND_TRIGGERS") return { ok: true, checkpoints: 1 };
      if (message.type === "DOOMFILTER_GET_LIVE_CAPTIONS") return { ok: false };
      return { ok: true };
    },
    onActivated: { addListener: () => {} },
    onUpdated: { addListener: () => {} }
  },
  scripting: {
    insertCSS: async () => [],
    executeScript: async () => [{
      result: {
        source: "pot-timedtext",
        debugReason: "pot-url",
        segments: [
          { start: 0, end: 2, text: "hint segment one two three four" },
          { start: 2, end: 4, text: "hint segment five six seven eight" },
          { start: 4, end: 6, text: "hint segment nine ten eleven twelve" }
        ]
      }
    }]
  }
};

const streamLines = [
  JSON.stringify({ type: "step", step_id: "transcript", status: "running", message: "Receiving browser subtitles\u2026", elapsed_sec: 0.1 }),
  JSON.stringify({ type: "step", step_id: "transcript", status: "done", message: "\u2713 Transcript ready (42 segments \u00B7 5m 00s via browser)", elapsed_sec: 0.4 }),
  JSON.stringify({ type: "step", step_id: "split", status: "done", message: "Splitting transcript into 2 parallel part(s)\u2026", elapsed_sec: 0.5 }),
  JSON.stringify({ type: "step", step_id: "part1", status: "warn", message: "Groq unavailable \u2014 local fallback", elapsed_sec: 0.9 }),
  JSON.stringify({ type: "meta", total_parts: 2, duration_sec: 300, transcript_source: "captions" }),
  JSON.stringify({ type: "part_ready", part: 1, total_parts: 2, triggers: [{ id: "claim_1", trigger_sec: 20, verdict: "FALSE", headline: "First", claim: "first claim", explanation: "first explanation", sources: [{ title: "Src", url: "https://example.com/a" }] }] }),
  JSON.stringify({ type: "part_ready", part: 2, total_parts: 2, triggers: [{ id: "claim_2", trigger_sec: 120, verdict: "VERIFIED", headline: "Second", claim: "second claim" }] }),
  JSON.stringify({
    type: "forensics_ready",
    deepfake_analysis: {
      status: "COMPLETED", verdict: "SUSPICIOUS_MANIPULATION", deepfake_score: 0.6,
      visual_vit_prob: 0.7, fft_artifact_score: 0.1, lip_sync_correlation: 0.2,
      lip_sync_status: "LIP_SYNC_MISMATCH", frames_analyzed: 8, sampled_window_sec: [5, 9]
    },
    deepfake_trigger: { id: "claim_deepfake", trigger_sec: 9, verdict: "MISLEADING", headline: "Lip-Sync Mismatch", kind: "deepfake" }
  }),
  JSON.stringify({ type: "done", total_triggers: 3 })
];
const joined = streamLines.join("\n") + "\n";
const cut = Math.floor(joined.length / 3);
const chunks = [joined.slice(0, cut), joined.slice(cut)];
const encoder = new TextEncoder();

async function fakeFetch(url, options) {
  const u = String(url);
  if (u.endsWith("/health")) {
    return {
      ok: true, status: 200,
      json: async () => ({ deepfake_status: "ACTIVE_LOCAL", llm_configured: true }),
      text: async () => "{}"
    };
  }
  if (u.endsWith("/analyze/stream")) {
    streamCalls.push({
      url: u,
      body: options && options.body ? JSON.parse(options.body) : null,
      headers: (options && options.headers) || {}
    });
    let i = 0;
    return {
      ok: true, status: 200,
      body: {
        getReader: () => ({
          read: async () => {
            if (i >= chunks.length) return { done: true, value: undefined };
            const value = encoder.encode(chunks[i]);
            i += 1;
            return { done: false, value: value };
          }
        })
      }
    };
  }
  syncAnalyzeCalls.push(u);
  throw new Error("unexpected fetch (sync analyze must never be called): " + u);
}

const consoleFake = {
  log: (...args) => consoleLogs.push(args.join(" ")),
  info: (...args) => consoleLogs.push(args.join(" ")),
  warn: (...args) => consoleLogs.push(args.join(" ")),
  error: (...args) => { console.error(...args); }
};

const sandbox = {
  console: consoleFake,
  document: documentFake,
  chrome: chromeFake,
  fetch: fakeFetch,
  setTimeout: setTimeout,
  clearTimeout: clearTimeout,
  setInterval: setInterval,
  clearInterval: clearInterval,
  TextDecoder: TextDecoder,
  TextEncoder: TextEncoder,
  AbortController: AbortController,
  URL: URL,
  URLSearchParams: URLSearchParams
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

const ctx = vm.createContext(sandbox);
const code = fs.readFileSync(path.join(REPO_ROOT, "extension", "popup.js"), "utf8");
vm.runInContext(code, ctx, { filename: "popup.js" });

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Regression: reopening the popup mid-scan must reattach to the running
// background scan and anchor the elapsed timer to the scan's persisted
// startedAt — not reset it to zero and not start a duplicate scan.
async function runReattachTimerScenario(sleepFn) {
  const runningState = {
    tabId: 7,
    url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    status: "running",
    part: 1,
    totalParts: 5,
    armed: 2,
    totalTriggers: 2,
    triggers: [],
    firstTriggerSec: null,
    deepfakeAnalysis: null,
    detail: "",
    startedAt: Date.now() - 65000,
    steps: [
      { step_id: "transcript", status: "done", message: "\u2713 Transcript ready (310 segments)", elapsed_sec: 1 },
      { step_id: "part1", status: "running", message: "Part 1/5: Searching 4 claims\u2026", elapsed_sec: 12 }
    ],
    updatedAt: Date.now()
  };
  const messages = [];
  const localElements = new Map();
  const byId = (id) => {
    if (!localElements.has(id)) localElements.set(id, new FakeElement("div"));
    return localElements.get(id);
  };
  const doc = {
    readyState: "complete",
    getElementById: byId,
    querySelector: () => new FakeElement("div"),
    querySelectorAll: () => [],
    createElement: (tag) => new FakeElement(tag),
    addEventListener: () => {},
    body: new FakeElement("body"),
    head: new FakeElement("head")
  };
  const chrome = {
    runtime: {
      onMessage: { addListener: () => {} },
      sendMessage: async (message) => {
        messages.push(message);
        if (message.type === "DOOMFILTER_GET_SCAN_STATE") return { ok: true, state: runningState };
        return undefined;
      }
    },
    storage: {
      local: {
        get: async (defaults) => Object.assign({}, defaults, { autoPauseVoice: true, doomfilterApiKey: "" }),
        set: async () => {}
      },
      onChanged: { addListener: () => {} }
    },
    tabs: {
      query: async () => [{ id: 7, url: NAV_URL, title: "Big Claim Video - YouTube" }],
      sendMessage: async () => ({ ok: true }),
      onActivated: { addListener: () => {} },
      onUpdated: { addListener: () => {} }
    },
    scripting: {
      insertCSS: async () => [],
      executeScript: async () => [{ result: { segments: [] } }]
    }
  };
  const sandbox2 = {
    console: consoleFake,
    document: doc,
    chrome: chrome,
    fetch: fakeFetch,
    setTimeout: setTimeout,
    clearTimeout: clearTimeout,
    setInterval: setInterval,
    clearInterval: clearInterval,
    TextDecoder: TextDecoder,
    TextEncoder: TextEncoder,
    AbortController: AbortController,
    URL: URL,
    URLSearchParams: URLSearchParams
  };
  sandbox2.window = sandbox2;
  sandbox2.globalThis = sandbox2;
  const ctx2 = vm.createContext(sandbox2);
  vm.runInContext(code, ctx2, { filename: "popup.js" });
  await sleepFn(800); // init reattach + at least one 500ms elapsed tick

  if (messages.some((m) => m.type === "DOOMFILTER_START_SCAN")) {
    fail("popup reopen started a duplicate scan instead of reattaching: " + JSON.stringify(messages));
  }
  const detail = byId("statusDetail").textContent;
  if (detail.includes("(0:00)")) fail("elapsed timer reset to zero on popup reopen: " + detail);
  const reopenedLog = byId("pipelineLog");
  if (byId("pipelineFeed").hidden !== false) fail("reopened popup hid the persisted pipeline feed");
  if (reopenedLog.children.length !== 2) fail("reopened popup did not restore persisted steps: " + reopenedLog.children.length);
  if (!/\(1:0[5-9]\)/.test(detail)) {
    fail("elapsed timer did not anchor to persisted startedAt (~1:05): " + detail);
  }
}

(async function main() {
  await sleep(200);
  const scanBtn = elementById("scanBtn");
  if (!(scanBtn.listeners.click || []).length) fail("popup did not bind scan button click");

  scanBtn.dispatch("click");
  await sleep(600);

  if (syncAnalyzeCalls.length) {
    fail("popup fell back to sync analyze: " + JSON.stringify(syncAnalyzeCalls));
  }
  if (streamCalls.length !== 1) fail("expected exactly 1 stream fetch, got " + streamCalls.length);
  const body = streamCalls[0].body || {};
  if (body.url !== "https://www.youtube.com/watch?v=dQw4w9WgXcQ") {
    fail("stream body url not canonicalized: " + JSON.stringify(body));
  }
  if (!Array.isArray(body.transcript_segments) || body.transcript_segments.length !== 3) {
    fail("popup-stream did not send timedtext hint: " + JSON.stringify(body));
  }
  if (body.transcript_source !== "pot-timedtext") {
    fail("popup-stream hint source wrong: " + body.transcript_source);
  }
  if (!String(body.transcript_hint_debug || "").includes("pot-timedtext")) {
    fail("popup-stream hint debug missing: " + JSON.stringify(body.transcript_hint_debug));
  }
  if (body.video_title !== "Big Claim Video") {
    fail("popup-stream did not send cleaned video_title: " + JSON.stringify(body));
  }
  if ("force_refresh" in body) fail("popup-stream still sends force_refresh");
  if ((elementById("forceBtn").listeners.click || []).length) fail("Force Rescan button still wired");
  const pipelineLog = elementById("pipelineLog");
  if (elementById("pipelineFeed").hidden !== false) fail("pipeline feed stayed hidden after steps");
  if (!pipelineLog.children.length) fail("pipeline feed rendered no step rows");
  const rowTexts = pipelineLog.children.map((row) =>
    row.children.map((child) => child.textContent || "").join(" ")
  );
  if (!rowTexts.some((text) => text.includes("Transcript ready"))) fail("pipeline feed missing transcript row: " + rowTexts.join(" | "));
  if (!rowTexts.some((text) => text.includes("Groq unavailable"))) fail("pipeline feed missing warn row: " + rowTexts.join(" | "));
  if (!pipelineLog.children.some((row) => row.dataset.status === "warn")) fail("pipeline warn row status missing");
  if (!rowTexts.some((text) => /\d+:\d{2}/.test(text))) fail("pipeline rows missing M:SS timestamps: " + rowTexts.join(" | "));

  const startScan = runtimeMessages.find((m) => m.type === "DOOMFILTER_START_SCAN");
  if (!startScan) fail("popup never attempted background START_SCAN");
  if (!Array.isArray(startScan.transcript_segments) || startScan.transcript_segments.length !== 3) {
    fail("background attempt did not carry transcript hint: " + JSON.stringify(startScan));
  }

  const appends = sentToTab.filter((c) => c.message.type === "DOOMFILTER_APPEND_TRIGGERS");
  if (appends.length !== 3) {
    fail("expected 3 appends (part1, part2, deepfake), got " + appends.length + ": " + JSON.stringify(sentToTab));
  }
  const appendedIds = appends.map((c) => c.message.triggers[0] && c.message.triggers[0].id);
  if (appendedIds.join(",") !== "claim_1,claim_2,claim_deepfake") {
    fail("append order wrong: " + appendedIds.join(","));
  }

  if (!consoleLogs.some((line) => line.includes("scan transport: popup-stream"))) {
    fail("missing popup-stream transport debug log: " + JSON.stringify(consoleLogs));
  }

  const statusTitle = elementById("statusTitle").textContent;
  if (statusTitle !== "Armed: 3 checkpoints ready") {
    fail("final status title wrong: " + statusTitle);
  }

  // Final Conclusion report rendered from accumulated streamed triggers,
  // while armTab appends (asserted above) still fired for the overlay.
  const reportPanel = elementById("verdictReportPanel");
  if (reportPanel.hidden !== false) fail("verdict report panel stayed hidden after completion");
  const reportList = elementById("verdictReportList");
  if (reportList.children.length !== 3) {
    fail("report should show 2 cards + Load More, got " + reportList.children.length + " children");
  }
  const summaryPill = elementById("verdictSummaryPill");
  if (summaryPill.textContent !== "DEEPFAKE / FALSE" || summaryPill.dataset.kind !== "danger") {
    fail("summary pill wrong: " + summaryPill.textContent + "/" + summaryPill.dataset.kind);
  }
  const loadMore = reportList.children[reportList.children.length - 1];
  loadMore.dispatch("click");
  if (reportList.children.length < 4) fail("Load More did not append remaining card");

  // Lightning fired exactly once for this scan (still in its 2s window).
  const lightning = elementById("doomLightningOverlay");
  if (!lightning.classList.contains("active")) fail("lightning overlay did not fire on completion");

  // FLOAT button bound; without scripting support it hints instead of throwing.
  const floatBtn = elementById("floatBtn");
  if (!(floatBtn.listeners.click || []).length) fail("popup did not bind FLOAT button click");
  floatBtn.dispatch("click");
  await sleep(30);

  await runReattachTimerScenario(sleep);

  console.log("PASS popup-stream appends parts live, forwards hint, never calls sync /analyze");
  process.exit(0);
})().catch((error) => {
  console.error("FAIL harness error:", error && error.stack ? error.stack : error);
  process.exit(1);
});
