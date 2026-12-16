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
const sentToTab = [];
const sessionStore = new Map();

const chromeFake = {
  runtime: {
    onMessage: {
      addListener: (fn) => { messageListener = fn; }
    }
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
  JSON.stringify({ type: "meta", total_parts: 2, duration_sec: 300, transcript_source: "captions" }),
  JSON.stringify({ type: "part_ready", part: 1, total_parts: 2, triggers: [{ id: "claim_1", trigger_sec: 10, verdict: "FALSE", headline: "First", kind: "factcheck" }] }),
  JSON.stringify({ type: "part_ready", part: 2, total_parts: 2, triggers: [{ id: "claim_2", trigger_sec: 120, verdict: "VERIFIED", headline: "Second", kind: "factcheck" }] }),
  JSON.stringify({ type: "forensics_ready", deepfake_analysis: { status: "COMPLETED", verdict: "DEEPFAKE_DETECTED", frames_analyzed: 8 }, deepfake_trigger: { id: "claim_3", trigger_sec: 119, verdict: "FALSE", headline: "Deepfake", kind: "deepfake" } }),
  JSON.stringify({ type: "done", total_triggers: 3, cached: true })
];
// Split mid-line to exercise buffering in background.js.
const joined = lines.join("\n") + "\n";
const cut = Math.floor(joined.length / 3);
const chunks = [joined.slice(0, cut), joined.slice(cut)];
const encoder = new TextEncoder();

let lastFetchBody = null;
async function fakeFetch(url, options) {
  if (!String(url).endsWith("/analyze/stream")) throw new Error("unexpected url " + url);
  if (!options.headers["X-API-Key"]) throw new Error("missing api key header");
  lastFetchBody = JSON.parse(options.body);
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

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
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
    { type: "DOOMFILTER_START_SCAN", tabId: 7, url: "https://www.youtube.com/watch?v=x", forceRefresh: false, apiKey: "k", transcript_segments: [{ start: 0, end: 2, text: "hint segment one" }, { start: 2, end: 4, text: "hint segment two" }, { start: 4, end: 6, text: "hint segment three" }], transcript_source: "youtube-timedtext" },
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
  const appends = sentToTab.filter((c) => c.message.type === "DOOMFILTER_APPEND_TRIGGERS");
  if (appends.length < 3) fail("expected >=3 appends, got " + appends.length + ": " + JSON.stringify(sentToTab));
  if (appends[0].message.triggers[0].id !== "claim_1") fail("first append is not part 1 trigger");
  if (appends[1].message.triggers[0].id !== "claim_2") fail("second append is not part 2 trigger");
  if (appends[2].message.triggers[0].kind !== "deepfake") fail("third append is not deepfake trigger");

  const finalState = sessionStore.get("doomfilterScan");
  if (!finalState || finalState.status !== "complete") fail("session state not complete: " + JSON.stringify(finalState));
  if (finalState.totalTriggers !== 3) fail("totalTriggers=" + finalState.totalTriggers);

  const stateResponses = [];
  const keep = messageListener({ type: "DOOMFILTER_GET_SCAN_STATE", tabId: 7 }, {}, (r) => stateResponses.push(r));
  if (keep !== true) fail("GET_SCAN_STATE should return true (async)");
  await sleep(50);
  if (!stateResponses.length || !stateResponses[0].state || stateResponses[0].state.status !== "complete") {
    fail("GET_SCAN_STATE did not return completed state");
  }

  console.log("PASS background stream appends parts + forensics and persists state");
  process.exit(0);
})().catch((error) => {
  console.error("FAIL harness error:", error && error.stack ? error.stack : error);
  process.exit(1);
});
