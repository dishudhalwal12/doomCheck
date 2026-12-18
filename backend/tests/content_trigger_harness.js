/* Node harness for extension/content.js same-window trigger collision.
 *
 * Loads the real stickers.js + content.js in a vm with a minimal fake DOM,
 * arms a timeline with a deepfake trigger at 10.0s and a fact-check trigger
 * at 10.8s (same 1.5s window), then asserts both alerts are shown: first the
 * deepfake card, second the fact-check card ~2s after Resume.
 * Run directly: node backend/tests/content_trigger_harness.js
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
  constructor(el) {
    this.el = el;
  }
  add(name) {
    this.el._classes.add(name);
  }
  remove(name) {
    this.el._classes.delete(name);
  }
  toggle(name, force) {
    if (force) this.el._classes.add(name);
    else this.el._classes.delete(name);
  }
  contains(name) {
    return this.el._classes.has(name);
  }
}

class FakeEl {
  constructor(tag) {
    this.tagName = String(tag || "div").toUpperCase();
    this.nodeName = this.tagName;
    this.children = [];
    this.childNodes = this.children;
    this.parentNode = null;
    Object.defineProperty(this, "parentElement", {
      get() { return this.parentNode; }
    });
    this._classes = new Set();
    this.classList = new FakeClassList(this);
    this.style = {
      setProperty(key, value) {
        this[key] = value;
      }
    };
    this.listeners = {};
    this.attrs = {};
    this.textContent = "";
    this.isConnected = true;
    this.shadowRoot = null;
    this.tabIndex = 0;
  }
  get className() {
    return Array.from(this._classes).join(" ");
  }
  set className(value) {
    this._classes = new Set(String(value || "").split(/\s+/).filter(Boolean));
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  remove() {
    if (this.parentNode) {
      const idx = this.parentNode.children.indexOf(this);
      if (idx >= 0) this.parentNode.children.splice(idx, 1);
      this.parentNode = null;
    }
  }
  setAttribute(name, value) {
    this.attrs[name] = String(value);
    if (name === "class") this.className = String(value);
  }
  getAttribute(name) {
    return this.attrs[name];
  }
  removeAttribute(name) {
    delete this.attrs[name];
  }
  matches(sel) {
    return sel === ":popover-open" ? Boolean(this._popoverOpen) : false;
  }
  showPopover() {
    this._popoverOpen = true;
    this._showPopoverCalls = (this._showPopoverCalls || 0) + 1;
  }
  hidePopover() {
    this._popoverOpen = false;
    this._hidePopoverCalls = (this._hidePopoverCalls || 0) + 1;
  }
  addEventListener(type, fn) {
    (this.listeners[type] = this.listeners[type] || []).push(fn);
  }
  removeEventListener(type, fn) {
    if (this.listeners[type]) {
      this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
    }
  }
  dispatch(type, event) {
    const ev = event || {};
    if (!ev.preventDefault) ev.preventDefault = function () {};
    if (!ev.stopPropagation) ev.stopPropagation = function () {};
    (this.listeners[type] || []).slice().forEach((fn) => fn(ev));
  }
  querySelectorAll() {
    return [];
  }
  querySelector() {
    return null;
  }
  closest() {
    return null;
  }
  focus() {}
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 800, bottom: 450, width: 800, height: 450 };
  }
}

class FakeVideo extends FakeEl {
  constructor() {
    super("video");
    this.currentTime = 0;
    this.duration = 100;
    this.paused = true;
    this.seeking = false;
    this.readyState = 4;
    this.ended = false;
  }
  pause() {
    this.paused = true;
  }
  play() {
    this.paused = false;
    return Promise.resolve();
  }
}

const video = new FakeVideo();
const body = new FakeEl("body");
const docEl = new FakeEl("html");

const ytProgressContainer = new FakeEl("div");
const ytProgressBar = new FakeEl("div");
ytProgressContainer.appendChild(ytProgressBar);

const documentFake = {
  createElement: (tag) => new FakeEl(tag),
  createElementNS: (ns, tag) => new FakeEl(tag),
  querySelectorAll: (sel) => (sel === "*" ? [video] : []),
  querySelector: (sel) =>
    sel === ".ytp-progress-bar" ? ytProgressBar :
    sel === ".ytp-progress-container" ? ytProgressContainer : null,
  body,
  documentElement: docEl,
  addEventListener: () => {},
  removeEventListener: () => {},
  fullscreenElement: null,
  importNode: (node) => node
};

let messageListener = null;
const chromeFake = {
  runtime: {
    onMessage: {
      addListener: (fn) => {
        messageListener = fn;
      }
    }
  },
  storage: {
    local: {
      get: (defaults) => Promise.resolve(Object.assign({}, defaults)),
      set: () => Promise.resolve()
    },
    onChanged: { addListener: () => {} }
  }
};

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  URL,
  URLSearchParams,
  document: documentFake,
  chrome: chromeFake,
  location: {
    hostname: "www.youtube.com",
    pathname: "/watch",
    search: "?v=dQw4w9WgXcQ",
    href: "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  },
  innerWidth: 1280,
  innerHeight: 720,
  addEventListener: () => {},
  removeEventListener: () => {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
  getComputedStyle: () => ({ display: "block", visibility: "visible", opacity: "1" }),
  MutationObserver: class {
    observe() {}
    disconnect() {}
  },
  DOMParser: class {
    parseFromString() {
      return {
        documentElement: new FakeEl("svg"),
        getElementsByTagName: () => []
      };
    }
  }
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

const ctx = vm.createContext(sandbox);
for (const rel of ["extension/stickers.js", "extension/content.js"]) {
  const code = fs.readFileSync(path.join(REPO_ROOT, rel), "utf8");
  vm.runInContext(code, ctx, { filename: rel });
}

if (typeof messageListener !== "function") {
  fail("content.js did not register a message listener");
}

function collectText(el, out) {
  out = out || [];
  if (el.textContent) out.push(el.textContent);
  el.children.forEach((child) => collectText(child, out));
  return out.join(" | ");
}

function findByClass(el, name) {
  if (el._classes && el._classes.has(name)) return el;
  for (const child of el.children) {
    const found = findByClass(child, name);
    if (found) return found;
  }
  return null;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

(async function main() {
  const responses = [];
  messageListener(
    {
      type: "DOOMFILTER_ARM",
      timeline: {
        url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        triggers: [
          {
            id: "deep1",
            trigger_sec: 10.0,
            verdict: "FALSE",
            sticker: "HULK_NO_CAP",
            headline: "Deepfake Detected",
            claim: "synthetic face",
            explanation: "forensics hit",
            voice_script: "deepfake detected",
            sources: [],
            kind: "deepfake",
            deepfake_score: 0.9,
            lip_sync_status: "LIP_SYNC_MISMATCH",
            lip_sync_correlation: 0.1
          },
          {
            id: "fact1",
            trigger_sec: 10.8,
            verdict: "MISLEADING",
            sticker: "TONY_DONT_LIE",
            headline: "Fact Check Second",
            claim: "second claim",
            explanation: "second explanation",
            voice_script: "second fact check",
            sources: []
          }
        ]
      }
    },
    {},
    (response) => responses.push(response)
  );

  if (!responses.length || !responses[0].ok || responses[0].checkpoints !== 2) {
    fail("DOOMFILTER_ARM did not arm 2 checkpoints: " + JSON.stringify(responses));
  }
  await sleep(50);

  video.currentTime = 10.1;
  video.dispatch("timeupdate");
  if (!video.paused) fail("first (deepfake) trigger did not pause playback");
  await sleep(2600); // full-frame sticker takeover (1.8s hold) + FLIP (0.45s) -> card
  let text = collectText(body);
  if (!text.includes("Deepfake Detected")) fail("deepfake card not shown first; saw: " + text);
  if (text.includes("Fact Check Second")) fail("second trigger shown inline instead of deferred");

  const resume = findByClass(body, "doomfilter-btn-resume");
  if (!resume) fail("Resume button not found");
  resume.dispatch("click");
  if (video.paused) fail("Resume did not resume playback");

  await sleep(4600); // ~2s defer + 2.25s reveal sequence for the second trigger
  text = collectText(body);
  if (!text.includes("Fact Check Second")) {
    fail("deferred second trigger not shown ~2s after Resume; saw: " + text);
  }
  if (!video.paused) fail("deferred second trigger did not pause playback again");

  // --- Progress-bar markers: built at arm, clickable, live-appended ---
  function findAllByClass(el, name, out) {
    out = out || [];
    if (el._classes && el._classes.has(name)) out.push(el);
    el.children.forEach((child) => findAllByClass(child, name, out));
    return out;
  }
  let markers = findAllByClass(ytProgressContainer, "doomfilter-marker");
  if (markers.length !== 2) fail("expected 2 progress markers, got " + markers.length);
  if (markers[0].style.left !== "10%") fail("first marker left=" + markers[0].style.left + " expected 10%");
  const markerLabel = String(markers[0].title || "").toUpperCase();
  if (!markerLabel.includes("DEEPFAKE") && !markerLabel.includes("CAP DETECTED") && !markerLabel.includes("FALSE")) {
    fail("first marker tooltip missing verdict: " + markers[0].title);
  }

  // Click first marker: seeks to trigger-0.3, pauses, opens its card now.
  markers[0].dispatch("click");
  if (Math.abs(Number(video.currentTime) - 9.7) > 0.001) {
    fail("marker click seek wrong: currentTime=" + video.currentTime);
  }
  await sleep(2600); // marker click also plays the reveal sequence first
  text = collectText(body);
  if (!text.includes("Deepfake Detected")) fail("marker click did not open deepfake card; saw: " + text);
  if (video.paused !== true) fail("marker click did not pause");

  // Live append (streaming part): new trigger merges + marker repaints.
  const appendResponses = [];
  messageListener(
    {
      type: "DOOMFILTER_APPEND_TRIGGERS",
      triggers: [{
        id: "claim_9", trigger_sec: 50.0, verdict: "VERIFIED", sticker: "VERIFIED_SHIELD",
        headline: "Appended Fact", claim: "appended claim", explanation: "appended",
        voice_script: "appended fact", sources: []
      }]
    },
    {},
    (r) => appendResponses.push(r)
  );
  if (!appendResponses.length || !appendResponses[0].ok || appendResponses[0].checkpoints !== 3) {
    fail("append did not merge to 3 checkpoints: " + JSON.stringify(appendResponses));
  }
  markers = findAllByClass(ytProgressContainer, "doomfilter-marker");
  if (markers.length !== 3) fail("expected 3 markers after append, got " + markers.length);
  if (markers[2].style.left !== "50%") fail("appended marker left=" + markers[2].style.left + " expected 50%");

  // --- Fullscreen popover: host reparents into fsEl + top-layer promotion ---
  const resumeNow = findByClass(body, "doomfilter-btn-resume");
  if (!resumeNow) fail("resume button missing before fullscreen scenario");
  resumeNow.dispatch("click");
  await sleep(30);

  const fsEl = new FakeEl("div");
  fsEl.nodeType = 1;
  const fsAppendResponses = [];
  messageListener(
    {
      type: "DOOMFILTER_APPEND_TRIGGERS",
      triggers: [{
        id: "claim_10", trigger_sec: 60.0, verdict: "FALSE", sticker: "HULK_NO_CAP",
        headline: "Fullscreen Fact", claim: "fs claim", explanation: "fs explanation",
        voice_script: "fullscreen fact", sources: []
      }]
    },
    {},
    (r) => fsAppendResponses.push(r)
  );
  if (!fsAppendResponses.length || fsAppendResponses[0].checkpoints !== 4) {
    fail("fullscreen-scenario append did not merge to 4: " + JSON.stringify(fsAppendResponses));
  }
  documentFake.fullscreenElement = fsEl;
  const fsMarkers = findAllByClass(ytProgressContainer, "doomfilter-marker");
  if (fsMarkers.length !== 4) fail("expected 4 markers before fullscreen click, got " + fsMarkers.length);
  fsMarkers[3].dispatch("click");
  await sleep(2600); // reveal sequence plays before the fullscreen card unfurls
  await sleep(30);
  const fsHost = findByClass(fsEl, "doomfilter-overlay-host");
  if (!fsHost) fail("overlay host was not mounted inside the fullscreen element");
  if (!fsHost._classes.has("doomfilter-overlay-host--fullscreen")) {
    fail("fullscreen host class missing: " + fsHost.className);
  }
  if (fsHost.attrs.popover !== "manual") fail("host popover attr not manual: " + JSON.stringify(fsHost.attrs));
  if (!fsHost._popoverOpen || !(fsHost._showPopoverCalls >= 1)) {
    fail("host popover was not opened in fullscreen");
  }
  const fsText = collectText(fsEl);
  if (!fsText.includes("Fullscreen Fact")) fail("fullscreen card text missing; saw: " + fsText);
  const fsResume = findByClass(fsEl, "doomfilter-btn-resume");
  if (!fsResume) fail("fullscreen resume button not found inside fsEl");
  fsResume.dispatch("click");
  if (!(fsHost._hidePopoverCalls >= 1) || fsHost._popoverOpen) {
    fail("popover was not hidden on dismiss");
  }
  documentFake.fullscreenElement = null;

  // The standalone deepfake pipeline arms deepfake-kind triggers too.
  const deepAppendResponses = [];
  messageListener(
    {
      type: "DOOMFILTER_APPEND_TRIGGERS",
      triggers: [{
        id: "claim_deep", trigger_sec: 70.0, verdict: "MISLEADING", sticker: "TONY_DONT_LIE",
        headline: "Deepfake Armed", claim: "deep claim", explanation: "deep explanation",
        voice_script: "deep", sources: [], kind: "deepfake", deepfake_score: 0.95
      }]
    },
    {},
    (r) => deepAppendResponses.push(r)
  );
  if (!deepAppendResponses.length || deepAppendResponses[0].checkpoints !== 5) {
    fail("deepfake trigger was not appended: " + JSON.stringify(deepAppendResponses));
  }
  const finalMarkers = findAllByClass(ytProgressContainer, "doomfilter-marker");
  if (finalMarkers.length !== 5) fail("deepfake trigger did not create a marker: " + finalMarkers.length);

  // --- Live scan pill: shows progress, hides under HUD, fades after done ---
  messageListener(
    {
      type: "DOOMFILTER_SCAN_PROGRESS",
      scan: {
        status: "running",
        steps: [{ step_id: "part1", status: "running", message: "Part 1/2: Searching 2 claims\u2026", elapsed_sec: 3 }],
        armed: 1, part: 1, totalParts: 2,
        startedAt: Date.now() - 4000, url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
      }
    },
    {},
    () => {}
  );
  await sleep(30);
  const pillHost = findByClass(body, "doomfilter-scan-pill-host");
  if (!pillHost) fail("scan pill host was not mounted");
  const pill = findByClass(body, "doomfilter-scan-pill");
  if (!pill) fail("scan pill element missing");
  const pillText = collectText(pill);
  if (!pillText.includes("DOOMFILTER")) fail("pill text missing brand: " + pillText);
  if (!pillText.includes("Searching 2 claims")) fail("pill text missing step message: " + pillText);
  if (!pillText.includes("1 armed")) fail("pill text missing armed count: " + pillText);

  // --- Lightning: RED jagged SVG on the danger (FALSE) trigger ---
  const markersForPill = findAllByClass(ytProgressContainer, "doomfilter-marker");
  markersForPill[0].dispatch("click");
  await sleep(30); // lightning fx lives only 1.5s — assert it before the reveal wait
  if (pillHost.style.display !== "none") fail("scan pill not hidden while HUD card open: " + pillHost.style.display);
  let fx = findByClass(body, "doomcheck-lightning-fx");
  if (!fx) fail("lightning fx layer missing on danger trigger");
  if (fx.attrs["data-lightning"] !== "danger") fail("danger lightning attr wrong: " + JSON.stringify(fx.attrs));
  const boltSvg = findByClass(fx, "doomcheck-lightning-svg");
  if (!boltSvg) fail("lightning SVG missing");
  if (boltSvg.attrs.viewBox !== "0 0 1280 720") fail("lightning viewBox wrong: " + boltSvg.attrs.viewBox);
  if (findAllByClass(fx, "df-bolt-glow").length < 5) fail("jagged bolt glow paths missing");
  if (findAllByClass(fx, "df-bolt-core").length < 5) fail("bolt core paths missing");
  await sleep(2600); // reveal sequence completes -> card (with Resume) unfurls

  const pillResume = findByClass(body, "doomfilter-btn-resume");
  if (!pillResume) fail("resume missing after pill-lightning scenario");
  pillResume.dispatch("click");
  await sleep(30);
  if (pillHost.style.display === "none") fail("scan pill not restored after HUD dismiss");

  // --- Lightning: GREEN jagged SVG on the VERIFIED trigger ---
  const verifiedMarkers = findAllByClass(ytProgressContainer, "doomfilter-marker");
  verifiedMarkers[2].dispatch("click");
  await sleep(30);
  fx = findByClass(body, "doomcheck-lightning-fx");
  if (!fx) fail("lightning fx layer missing on verified trigger");
  if (fx.attrs["data-lightning"] !== "safe") fail("safe lightning attr wrong: " + JSON.stringify(fx.attrs));
  const verifiedResume = findByClass(body, "doomfilter-btn-resume");
  if (verifiedResume) verifiedResume.dispatch("click");
  await sleep(30);

  // --- Pill fades + removes 2.5s after scan completes ---
  messageListener(
    { type: "DOOMFILTER_SCAN_PROGRESS", scan: { status: "complete", steps: [], armed: 4, part: 2, totalParts: 2, startedAt: Date.now() - 9000, url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ" } },
    {},
    () => {}
  );
  await sleep(30);
  if (!pillHost._classes.has("is-fading")) fail("scan pill did not start fading on complete");
  await sleep(2600);
  if (findByClass(body, "doomfilter-scan-pill-host")) fail("scan pill was not removed after fade-out");

  console.log("PASS content trigger collision preserves both triggers");
  process.exit(0);
})().catch((error) => {
  console.error("FAIL harness error:", error && error.stack ? error.stack : error);
  process.exit(1);
});
