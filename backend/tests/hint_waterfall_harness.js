/*
 * Hint waterfall harness: yt_pot_sniffer URL+body capture and the popup
 * Tier 1/Tier 2 MAIN-world extractor (pot body, pot URL, SPA-stale guard).
 * Run: node backend/tests/hint_waterfall_harness.js
 */
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

function fail(msg) {
  console.error("FAIL: " + msg);
  process.exit(1);
}
const EXT = path.join(__dirname, "..", "..", "extension");

// ---------------------------------------------------------------------------
// Part A: yt_pot_sniffer.js
// ---------------------------------------------------------------------------
function makeSnifferSandbox() {
  const observers = [];
  class FakePerformanceObserver {
    constructor(cb) { this.cb = cb; observers.push(this); }
    observe() {}
    takeRecords() { return []; }
  }
  const listeners = {};
  const windowObj = {
    addEventListener: (name, fn) => { (listeners[name] = listeners[name] || []).push(fn); },
    fetch: null,
    XMLHttpRequest: null,
  };
  const sandbox = {
    window: windowObj,
    document: { documentElement: { classList: { add() {}, remove() {} } } },
    performance: { getEntriesByType: () => [] },
    PerformanceObserver: FakePerformanceObserver,
    URLSearchParams,
    Date, Math, JSON, Object, Array, String, Number, Boolean, RegExp, Error, Promise, Set, Map,
    setTimeout, clearTimeout, console,
  };
  windowObj.performance = sandbox.performance;
  vm.createContext(sandbox);
  return { sandbox, observers, windowObj };
}

async function testSniffer() {
  const { sandbox, observers, windowObj } = makeSnifferSandbox();
  // Original fetch the spy wraps.
  const fetchCalls = [];
  windowObj.fetch = async (url) => {
    fetchCalls.push(String(url));
    return {
      clone: () => ({
        text: async () => JSON.stringify({ events: [{ tStartMs: 0, segs: [{ utf8: "hello" }] }] }),
      }),
    };
  };
  windowObj.XMLHttpRequest = class FakeXHR {
    constructor() { this.listeners = {}; }
    addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); }
    open(method, url) { this._url = url; }
    triggerLoad(text) { this.responseText = text; (this.listeners.load || []).forEach((f) => f()); }
  };
  const code = fs.readFileSync(path.join(EXT, "yt_pot_sniffer.js"), "utf8");
  vm.runInContext(code, sandbox);

  // Observer captures a pot= timedtext URL keyed by video id.
  if (!observers.length) fail("sniffer did not register a PerformanceObserver");
  observers[0].cb({
    getEntries: () => [{ name: "https://www.youtube.com/api/timedtext?v=ABCDEFGHIJK&lang=en&pot=XYZ&fmt=json3" }],
  });
  const urls = windowObj.__doomfilterPotUrls;
  if (!urls || !urls["ABCDEFGHIJK"] || !urls["ABCDEFGHIJK"].length) fail("pot URL not recorded: " + JSON.stringify(urls));
  if (!urls["ABCDEFGHIJK"][0].hasPot) fail("hasPot not detected");

  // Fetch spy caches timedtext body; non-timedtext untouched.
  await windowObj.fetch("https://www.youtube.com/api/timedtext?v=ABCDEFGHIJK&lang=en&pot=XYZ");
  await windowObj.fetch("https://example.com/other");
  await new Promise((r) => setTimeout(r, 10));
  const bodies = windowObj.__doomfilterPotBodies;
  if (!bodies || !bodies["ABCDEFGHIJK"]) fail("timedtext body not cached: " + JSON.stringify(bodies));
  if (!String(bodies["ABCDEFGHIJK"].text).includes("hello")) fail("cached body wrong");

  // XHR spy caches too.
  const xhr = new windowObj.XMLHttpRequest();
  xhr.open("GET", "https://www.youtube.com/api/timedtext?v=ZZZZZZZZZZZ&lang=hi&pot=P2");
  xhr.triggerLoad('<transcript><p t="0" d="1000">hello captions from xhr body</p></transcript>');
  if (!bodies["ZZZZZZZZZZZ"]) fail("XHR timedtext body not cached");

  // Eviction: bodies capped to last 3 videos.
  for (const vid of ["AAAAAAAAAAA", "BBBBBBBBBBB"]) {
    await windowObj.fetch("https://www.youtube.com/api/timedtext?v=" + vid + "&pot=P");
  }
  await new Promise((r) => setTimeout(r, 10));
  const keys = Object.keys(windowObj.__doomfilterPotBodies);
  if (keys.length > 3) fail("body cache not capped to 3 videos: " + keys.join(","));
  if (windowObj.__doomfilterPotBodies["ABCDEFGHIJK"]) fail("oldest body should have been evicted");
  console.log("PASS sniffer pot-url + body cache + eviction");
}

// ---------------------------------------------------------------------------
// Part B: popup Tier1/Tier2 extractor (extracted function source, vm MAIN ctx)
// ---------------------------------------------------------------------------
function extractPopupFunction() {
  const src = fs.readFileSync(path.join(EXT, "popup.js"), "utf8");
  const start = src.indexOf("function extractYouTubeTimedtextInPage()");
  if (start === -1) fail("extractYouTubeTimedtextInPage not found in popup.js");
  const end = src.indexOf("function debugLabelForHint", start);
  if (end === -1) fail("debugLabelForHint marker not found");
  return src.slice(start, end);
}

function makeMainSandbox(cfg) {
  const fetchCalls = [];
  const windowObj = {
    location: { search: "?v=" + cfg.videoId, pathname: "/watch" },
    ytInitialData: cfg.ytInitialData || null,
    ytInitialPlayerResponse: cfg.playerResponse || null,
    ytcfg: {
      get: (k) => (k === "INNERTUBE_API_KEY" ? "APIKEY123" : cfg.innertubeContext || { client: { clientName: "WEB" } }),
    },
    __doomfilterPotUrls: cfg.potUrls || {},
    __doomfilterPotBodies: cfg.potBodies || {},
    fetch: async (url, init) => {
      fetchCalls.push({ url: String(url), init });
      if (cfg.fetchImpl) return cfg.fetchImpl(String(url), init);
      return { ok: true, status: 200, text: async () => "", json: async () => ({}) };
    },
  };
  const documentObj = {
    documentElement: { classList: { add() {}, remove() {} } },
    getElementById: () => cfg.playerEl || null,
    querySelector: (sel) => {
      if (sel === "ytd-watch-flexy") return cfg.flexyEl || null;
      if (sel === ".ytp-subtitles-button") return cfg.ccButton || null;
      return null;
    },
  };
  const sandbox = {
    window: windowObj,
    document: documentObj,
    performance: { getEntriesByType: () => cfg.perfEntries || [] },
    URLSearchParams, Date, Math, JSON, Object, Array, String, Number, Boolean, RegExp, Error, Promise, Set, Map,
    setTimeout, clearTimeout, console,
  };
  sandbox.window.location = windowObj.location;
  sandbox.fetch = windowObj.fetch;
  vm.createContext(sandbox);
  return { sandbox, fetchCalls, windowObj, documentObj };
}

async function runExtractor(cfg) {
  const fnText = extractPopupFunction();
  const { sandbox, fetchCalls } = makeMainSandbox(cfg);
  const fn = vm.runInContext("(" + fnText + ")", sandbox);
  const result = await fn();
  return { result, fetchCalls };
}

function json3Body(text) {
  return JSON.stringify({ events: [
    { tStartMs: 1000, dDurationMs: 2000, segs: [{ utf8: text }] },
    { tStartMs: 3000, dDurationMs: 2000, segs: [{ utf8: text + " two" }] },
    { tStartMs: 5000, dDurationMs: 2000, segs: [{ utf8: text + " three" }] },
  ] });
}

async function testExtractor() {
  const VID = "ABCDEFGHIJK";

  // (c) Cached pot body wins with zero network.
  {
    const { result, fetchCalls } = await runExtractor({
      videoId: VID,
      potBodies: { [VID]: { text: json3Body("cached caption one") } },
      fetchImpl: async () => { throw new Error("network must not be called"); },
    });
    if (result.source !== "pot-body") fail("expected pot-body, got " + JSON.stringify(result));
    if (result.segments.length !== 3 || result.segments[0].start !== 1) fail("pot-body parse wrong: " + JSON.stringify(result.segments));
    if (fetchCalls.length) fail("pot-body path made network calls");
  }

  // (d) Captured pot URL fetched and parsed (json3).
  {
    const { result } = await runExtractor({
      videoId: VID,
      perfEntries: [{ name: "https://www.youtube.com/api/timedtext?v=" + VID + "&lang=en&pot=TOK&fmt=json3" }],
      fetchImpl: async () => ({ ok: true, status: 200, text: async () => json3Body("fetched caption") }),
    });
    if (result.source !== "pot-timedtext") fail("expected pot-timedtext, got " + JSON.stringify(result));
  }

  // (a) SPA-stale ytInitialData rejected; ytd-watch-flexy data used for Tier 2.
  {
    const paramsFor = (vid) => "PARAMS-" + vid;
    const staleData = {
      currentVideoEndpoint: { watchEndpoint: { videoId: "OLDDDDDDDDD" } },
      engagementPanels: [{ getTranscriptEndpoint: { params: paramsFor("OLD") } }],
    };
    const flexyData = {
      currentVideoEndpoint: { watchEndpoint: { videoId: VID } },
      deep: { nested: [{ getTranscriptEndpoint: { params: paramsFor(VID) } }] },
    };
    let seenBody = null;
    const { result } = await runExtractor({
      videoId: VID,
      ytInitialData: staleData,
      flexyEl: { data: flexyData },
      fetchImpl: async (url, init) => {
        seenBody = init && init.body ? JSON.parse(init.body) : null;
        const seg = (s, e, t) => ({ transcriptSegmentRenderer: { startMs: String(s), endMs: String(e), snippet: { runs: [{ text: t }] } } });
        return {
          ok: true, status: 200,
          json: async () => ({ actions: [{ content: { initialSegments: [
            seg(0, 2000, "tier two caption"),
            seg(2000, 4000, "second segment"),
            seg(4000, 6000, "third segment"),
          ] } }] }),
        };
      },
    });
    if (result.source !== "get_transcript") fail("expected get_transcript via flexy, got " + JSON.stringify(result));
    if (!seenBody || seenBody.params !== paramsFor(VID)) fail("Tier2 used wrong/stale params: " + JSON.stringify(seenBody));
    if (result.segments.length !== 3 || result.segments[0].text !== "tier two caption") fail("Tier2 parse wrong: " + JSON.stringify(result.segments));
  }

  // (b) Stale ytInitialData + no flexy => honest failure with tier2-stale reason.
  {
    const { result } = await runExtractor({
      videoId: VID,
      ytInitialData: {
        currentVideoEndpoint: { watchEndpoint: { videoId: "OLDDDDDDDDD" } },
        x: { getTranscriptEndpoint: { params: "PARAMS-OLD" } },
      },
      fetchImpl: async () => { throw new Error("Tier2 must not be called with stale params"); },
    });
    if (result.source !== "failed") fail("expected failed, got " + JSON.stringify(result));
    if (!String(result.debugReason).includes("tier2-stale-ytInitialData")) fail("missing stale reason: " + result.debugReason);
  }

  console.log("PASS extractor pot-body / pot-url / SPA guard (flexy + stale)");
}

(async () => {
  await testSniffer();
  await testExtractor();
  console.log("PASS hint waterfall harness");
})().catch((e) => { console.error("FAIL harness error:", e && e.stack || e); process.exit(1); });
