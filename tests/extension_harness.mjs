// DoomFilter extension harness: ROI geometry unit tests + static audits.
// Node built-ins only (no deps). Run: node tests/extension_harness.mjs
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const extDir = join(repoRoot, "extension");

let failures = 0;
let passes = 0;
function check(name, condition, detail) {
  if (condition) {
    passes += 1;
  } else {
    failures += 1;
    console.error(`FAIL: ${name}${detail ? " — " + detail : ""}`);
  }
}
function approx(a, b, eps = 0.6) {
  return Math.abs(Number(a) - Number(b)) <= eps;
}

// ---------------------------------------------------------------------------
// Load roi_utils.js in a vm sandbox (classic script, no DOM).
// ---------------------------------------------------------------------------
const roiSource = readFileSync(join(extDir, "roi_utils.js"), "utf8");
const sandbox = { console };
sandbox.globalThis = sandbox;
sandbox.module = { exports: {} };
vm.createContext(sandbox);
vm.runInContext(roiSource, sandbox, { filename: "roi_utils.js" });
const ROI = sandbox.module.exports.DoomFilterROI || sandbox.DoomFilterROI;
check("roi_utils loads and exports API", Boolean(ROI && ROI.computeRenderedVideoRect));

// Rendered-picture rect math (letterbox / vertical support).
{
  const contain = ROI.computeRenderedVideoRect({ width: 1000, height: 500 }, 1920, 1080, "contain");
  check("contain letterboxes 16:9 in wide box", approx(contain.height, 500) && approx(contain.width, 888.9, 1) && approx(contain.x, 55.6, 1) && approx(contain.y, 0), JSON.stringify(contain));
  const cover = ROI.computeRenderedVideoRect({ width: 1000, height: 500 }, 1920, 1080, "cover");
  check("cover fills and crops", approx(cover.width, 1000) && approx(cover.height, 562.5, 1) && cover.y < 0, JSON.stringify(cover));
  const fill = ROI.computeRenderedVideoRect({ width: 640, height: 360 }, 1920, 1080, "fill");
  check("fill stretches to box", approx(fill.width, 640) && approx(fill.height, 360) && approx(fill.x, 0) && approx(fill.y, 0));
  const reel = ROI.computeRenderedVideoRect({ width: 400, height: 700 }, 1080, 1920, "contain");
  check("vertical reel contain", approx(reel.height, 700) && approx(reel.width, 393.75, 1) && approx(reel.x, 3.1, 1), JSON.stringify(reel));
  check("unknown fit defaults to contain", approx(ROI.computeRenderedVideoRect({ width: 1000, height: 500 }, 1920, 1080, undefined).width, contain.width, 0.01));
}

// Crop box clamping.
{
  const def = ROI.defaultCropBox();
  check("default crop skips tickers/chyrons", def.x === 0.16 && def.y === 0.1 && def.w === 0.68 && def.h === 0.74);
  const clamped = ROI.clampCropBox({ x: 0.95, y: 0.95, w: 0.5, h: 0.5 });
  check("clampCropBox keeps min 15% inside frame", clamped.w >= 0.15 && clamped.h >= 0.15 && clamped.x + clamped.w <= 1.0001 && clamped.y + clamped.h <= 1.0001, JSON.stringify(clamped));
  const tiny = ROI.clampCropBox({ x: 0.2, y: 0.2, w: 0.01, h: 0.01 });
  check("clampCropBox expands tiny boxes to min", approx(tiny.w, 0.15) && approx(tiny.h, 0.15));
  check("isFullFrameBox", ROI.isFullFrameBox({ x: 0, y: 0, w: 1, h: 1 }) && !ROI.isFullFrameBox(def));
  check("normalizeCropBox rejects junk", ROI.normalizeCropBox({ x: "a" }) === null && ROI.normalizeCropBox(null) === null);
}

// Range defaults + clamps + live lockout.
{
  check("defaultRange near start", (() => { const r = ROI.defaultRange(0.5, 100); return r.startSec === 0 && approx(r.endSec, 15); })());
  check("defaultRange mid-video", (() => { const r = ROI.defaultRange(50, 100); return approx(r.startSec, 48) && approx(r.endSec, 60); })());
  check("defaultRange live is null", ROI.defaultRange(10, Infinity) === null && ROI.defaultRange(10, 0) === null && ROI.defaultRange(10, NaN) === null);
  const short = ROI.clampRange(1.9, 2.1, 3);
  check("clampRange enforces 2s min span", short.endSec - short.startSec >= 2 - 1e-9, JSON.stringify(short));
  const reelShort = ROI.clampRange(0.2, 0.4, 1.5);
  check("clampRange short-reel min span 1s", reelShort.endSec - reelShort.startSec >= 1 - 1e-9, JSON.stringify(reelShort));
  const wide = ROI.clampRange(0, 100, 100);
  check("clampRange soft max 60s", approx(wide.endSec - wide.startSec, 60, 0.01));
  const stamps = ROI.evenlySpacedTimestamps(10, 20, 4);
  check("evenlySpacedTimestamps endpoints", stamps.length === 4 && approx(stamps[0], 10) && approx(stamps[3], 20) && approx(stamps[1], 13.333, 0.01), JSON.stringify(stamps));
  check("range badge format", ROI.formatRangeBadge(62, 110) === "1:02 — 1:50 (48s)", ROI.formatRangeBadge(62, 110));
}

// Screenshot crop math (device pixels).
{
  const crop = ROI.computeScreenshotCrop({
    rect: { left: 100, top: 50, width: 400, height: 300 },
    viewportWidth: 1000, viewportHeight: 800, shotWidth: 2000, shotHeight: 1600
  });
  check("screenshot crop scales by shot/viewport", crop.x === 200 && crop.y === 100 && crop.width === 800 && crop.height === 600, JSON.stringify(crop));
}

// ---------------------------------------------------------------------------
// Static audits across extension/.
// ---------------------------------------------------------------------------
function walk(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) out.push(...walk(path));
    else out.push(path);
  }
  return out;
}
const extFiles = walk(extDir).filter((p) => /\.(js|css|html|json)$/.test(p));
let innerHTMLHits = [];
let orangeHits = [];
const ORANGE_RE = /#(?:f97316|fb923c|f59e0b|fbbf24|ea580c|fdba74|ffedd5|fff7ed|fef3c7|fef9c3|facc15|eab308|fde047|ff8c00|ffa500|ffd700|ffdf00|fff1f2|ff1e42)\b/i;
for (const file of extFiles) {
  const rel = relative(repoRoot, file);
  const text = readFileSync(file, "utf8");
  const lines = text.split("\n");
  lines.forEach((line, index) => {
    if (/\.(innerHTML|outerHTML)\b|insertAdjacentHTML|\beval\s*\(/.test(line)) innerHTMLHits.push(`${rel}:${index + 1}`);
    if (ORANGE_RE.test(line)) orangeHits.push(`${rel}:${index + 1}`);
  });
}
check("zero innerHTML/outerHTML/insertAdjacentHTML/eval usage", innerHTMLHits.length === 0, innerHTMLHits.slice(0, 5).join(", "));
check("zero orange/amber/yellow hexes", orangeHits.length === 0, orangeHits.slice(0, 5).join(", "));

const popupHtml = readFileSync(join(extDir, "popup.html"), "utf8");
const buttonCount = (popupHtml.match(/<button\b/g) || []).length;
check("exactly 4 static <button> in popup.html", buttonCount === 4, String(buttonCount));
check("popup.html loads roi_utils.js before popup.js",
  popupHtml.indexOf("roi_utils.js") !== -1 && popupHtml.indexOf("roi_utils.js") < popupHtml.indexOf("popup.js"));

const manifest = JSON.parse(readFileSync(join(extDir, "manifest.json"), "utf8"));
check("MV3 dual-background manifest intact",
  Boolean(manifest.background && manifest.background.service_worker && Array.isArray(manifest.background.scripts)));
const firstScripts = manifest.content_scripts && manifest.content_scripts[0] && manifest.content_scripts[0].js;
check("manifest content scripts order stickers < roi_utils < content",
  Array.isArray(firstScripts) && firstScripts.indexOf("roi_utils.js") > firstScripts.indexOf("stickers.js") &&
  firstScripts.indexOf("roi_utils.js") < firstScripts.indexOf("content.js"), JSON.stringify(firstScripts));
check("yt_pot_sniffer MAIN-world entry intact",
  (manifest.content_scripts || []).some((cs) => cs.world === "MAIN" && (cs.js || []).includes("yt_pot_sniffer.js")));

// Wiring spot-checks (source-level; behavior is covered by backend tests).
function readExt(name) {
  return readFileSync(join(extDir, name), "utf8");
}
const contentSrc = readExt("content.js");
const popupSrc = readExt("popup.js");
const backgroundSrc = readExt("background.js");
for (const needle of [
  "DOOMFILTER_OPEN_ROI_PICKER",
  "DOOMFILTER_CAPTURE_TAB_SHOT",
  "nextTwoFrames",
  "browser_text_tracks",
  "platform_ai_disclosure",
  "computeRenderedVideoRect",
  "resolveActiveVideoPermalink",
  "textTracks",
  "DOOMFILTER_DEEPFAKE_RESULT"
]) {
  check(`content.js wires ${needle}`, contentSrc.includes(needle));
}
for (const needle of ["DOOMFILTER_OPEN_ROI_PICKER", "probeFeedVideo", "roi_utils.js", '"stickers.js", "roi_utils.js", "content.js"']) {
  check(`popup.js wires ${needle}`, popupSrc.includes(needle));
}
for (const needle of ["DOOMFILTER_CAPTURE_TAB_SHOT", "captureVisibleTab", "senderTabId", "doomfilterApiKey", "DOOMFILTER_DEEPFAKE_RESULT"]) {
  check(`background.js wires ${needle}`, backgroundSrc.includes(needle));
}
check("content waits two rAFs before tab shots (nextTwoFrames pre-shot)",
  /await nextTwoFrames\(\);\s*\n\s*var targets/.test(contentSrc) || contentSrc.includes("await nextTwoFrames()"));
check("tab shots honor 600ms spacing", contentSrc.includes("sleepMs(600)"));

// Sniffer: XHR arraybuffer/json body capture + get_transcript spy (vm stubs).
{
  class FakeXHR {
    constructor() { this.listeners = {}; this.responseType = ""; this.response = null; this.responseText = ""; }
    open(method, url) { this.__url = url; }
    addEventListener(name, fn) { this.listeners[name] = fn; }
    __fire(type) { if (this.listeners[type]) this.listeners[type](); }
  }
  const sandbox2 = {
    console,
    XMLHttpRequest: FakeXHR,
    fetch: async () => { throw new Error("unused"); },
    performance: { getEntriesByType: () => [] },
    URLSearchParams,
    TextDecoder,
    ArrayBuffer,
    addEventListener: () => {}
  };
  sandbox2.window = sandbox2;
  sandbox2.location = { search: "?v=dQw4w9WgXcQ", pathname: "/watch", href: "https://www.youtube.com/watch?v=dQw4w9WgXcQ" };
  vm.createContext(sandbox2);
  vm.runInContext(readFileSync(join(extDir, "yt_pot_sniffer.js"), "utf8"), sandbox2, { filename: "yt_pot_sniffer.js" });
  check("sniffer exposes body decoder", typeof sandbox2.__doomfilterDecodeBody === "function");
  const jsonBody = JSON.stringify({ events: [{ tStartMs: 0, segs: [{ utf8: "hello world this is caption text" }] }] });
  const buf = new TextEncoder().encode(jsonBody).buffer;
  check("sniffer decodes arraybuffer timedtext", sandbox2.__doomfilterDecodeBody({ response: buf, responseType: "arraybuffer", responseText: "" }) === jsonBody);
  check("sniffer decodes json timedtext", sandbox2.__doomfilterDecodeBody({ response: { events: [1, 2, 3] }, responseType: "json", responseText: "" }) === JSON.stringify({ events: [1, 2, 3] }));
  const xhr = new FakeXHR();
  xhr.open("GET", "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=en&pot=abc");
  xhr.responseType = "arraybuffer";
  xhr.response = buf;
  xhr.__fire("load");
  check("sniffer caches arraybuffer timedtext body", Boolean(sandbox2.__doomfilterPotBodies && sandbox2.__doomfilterPotBodies.dQw4w9WgXcQ && sandbox2.__doomfilterPotBodies.dQw4w9WgXcQ.text === jsonBody));
  const xhr2 = new FakeXHR();
  xhr2.open("POST", "https://www.youtube.com/youtubei/v1/get_transcript?key=xyz");
  xhr2.responseType = "json";
  xhr2.response = { actions: [{ updateEngagementPanelAction: {} }], marker: "x".repeat(60) };
  xhr2.__fire("load");
  check("sniffer caches get_transcript body", Boolean(sandbox2.__doomfilterTranscriptBodies && sandbox2.__doomfilterTranscriptBodies.dQw4w9WgXcQ));
  const xhr3 = new FakeXHR();
  xhr3.open("POST", "https://www.youtube.com/youtubei/v1/get_panel?key=xyz");
  xhr3.responseType = "json";
  xhr3.response = { response: { engagementPanelSectionListRenderer: { marker: "y".repeat(60) } } };
  xhr3.__fire("load");
  check("sniffer caches get_panel body", Boolean(sandbox2.__doomfilterTranscriptBodies && sandbox2.__doomfilterTranscriptBodies.dQw4w9WgXcQ &&
    String(sandbox2.__doomfilterTranscriptBodies.dQw4w9WgXcQ.text).includes("engagementPanelSectionListRenderer")));
}

// Native transcript panel timestamp parsing (extracted pure helper).
{
  const startIdx = popupSrc.indexOf("function parseTranscriptPanelTimestamp");
  check("popup defines panel timestamp parser", startIdx !== -1);
  if (startIdx !== -1) {
    const endIdx = popupSrc.indexOf("async function harvestTranscriptPanel", startIdx);
    const fnText = popupSrc.slice(startIdx, endIdx);
    const sandbox3 = {};
    vm.createContext(sandbox3);
    vm.runInContext(fnText + "\nthis.__parseTs = parseTranscriptPanelTimestamp; this.__pair = pairPanelLines; this.__parseDom = parseTranscriptPanelDom;", sandbox3);
    check("panel timestamp 1:02", sandbox3.__parseTs("1:02") === 62);
    check("panel timestamp 1:02:05", sandbox3.__parseTs("1:02:05") === 3725);
    check("panel timestamp 12:34:56", sandbox3.__parseTs("12:34:56") === 45296);
    check("panel timestamp garbage is null", sandbox3.__parseTs("soon") === null);
    const paired = sandbox3.__pair(["0:20", "Earlier this week, the car stopped.", "0:26 At one point the car stopped.", "0:31", "Final line here"]);
    check("pairPanelLines pairs timestamp + following caption", paired.length === 3 && paired[0].start === 20 && paired[0].end === 26 && paired[0].text.includes("Earlier this week"), JSON.stringify(paired));
    check("pairPanelLines handles inline timestamp format", paired[1].start === 26 && paired[1].text === "At one point the car stopped.", JSON.stringify(paired));
    check("pairPanelLines last segment gets +4 end", paired[2].start === 31 && paired[2].end === 35, JSON.stringify(paired));
    // Strategy A (legacy rows) + B (view-model rows) + C (panel innerText)
    // against a stubbed document with switchable row sets.
    let domMode = "legacy";
    let panelStub = null;
    function fakeRow(tsText, bodyText) {
      return {
        querySelector(sel) {
          if (sel.includes("segment-timestamp") || sel.includes("timestamp")) return { textContent: tsText };
          if (sel.includes("segment-text") || sel.includes("role")) return { textContent: bodyText };
          return null;
        },
        innerText: tsText + "\n" + bodyText,
        textContent: tsText + bodyText
      };
    }
    const legacyRows = [fakeRow("0:20", "Earlier this week, the car stopped."), fakeRow("0:26", "At one point the car stopped."), fakeRow("0:31", "Third legacy line")];
    const vmRows = [fakeRow("0:26", "At one point the car stopped."), fakeRow("0:31", "Third view model line"), fakeRow("0:40", "Fourth view model line")];
    sandbox3.document = {
      querySelector(sel) { return panelStub; },
      querySelectorAll(sel) {
        if (sel.includes("ytd-transcript-segment-renderer")) return domMode === "legacy" ? legacyRows : [];
        if (sel.includes("transcript-segment-view-model")) return domMode === "viewmodel" ? vmRows : [];
        return [];
      }
    };
    const domLegacy = sandbox3.__parseDom();
    check("Strategy A parses legacy segment rows", domLegacy.length === 3 && domLegacy[0].start === 20 && domLegacy[0].text.includes("Earlier"), JSON.stringify(domLegacy));
    domMode = "viewmodel";
    const domVm = sandbox3.__parseDom();
    check("Strategy B parses view-model rows", domVm.length === 3 && domVm[0].text === "At one point the car stopped.", JSON.stringify(domVm));
    domMode = "universal";
    panelStub = {
      querySelectorAll() { return []; },
      innerText: "0:20\nEarlier this week, the car stopped.\n0:26 At one point the car stopped.\n0:31\nThird universal line"
    };
    const domUniversal = sandbox3.__parseDom();
    check("Strategy C pairs universal panel innerText lines", domUniversal.length === 3 && domUniversal[1].text === "At one point the car stopped.", JSON.stringify(domUniversal));
  }
  // get_transcript JSON: legacy renderer + 2026 view-model + generic nodes.
  {
    const collectStart = popupSrc.indexOf("function collectTranscriptSegments");
    const collectEnd = popupSrc.indexOf("function parseTranscriptPanelTimestamp", collectStart);
    check("popup defines collectTranscriptSegments", collectStart !== -1 && collectEnd > collectStart);
    if (collectStart !== -1 && collectEnd > collectStart) {
      const tsStart = popupSrc.indexOf("function parseTranscriptPanelTimestamp");
      const tsEnd = popupSrc.indexOf("function finishPanelSegments", tsStart);
      const collectText = popupSrc.slice(tsStart, tsEnd) + "\n" + popupSrc.slice(collectStart, collectEnd) + "\nthis.__collect = collectTranscriptSegments;";
      const sandbox4 = {};
      vm.createContext(sandbox4);
      vm.runInContext(collectText, sandbox4);
      const legacyOut = [];
      sandbox4.__collect({ transcriptSegmentRenderer: { startMs: "1000", endMs: "3000", snippet: { runs: [{ text: "Hello legacy" }] } } }, legacyOut, 0);
      check("get_transcript legacy renderer fixture", legacyOut.length === 1 && legacyOut[0].start === 1 && legacyOut[0].end === 3 && legacyOut[0].text === "Hello legacy", JSON.stringify(legacyOut));
      const vmOut = [];
      sandbox4.__collect({ transcriptSegmentViewModel: { startMs: "5000", endMs: "8000", snippet: { runs: [{ text: "New model text" }] } } }, vmOut, 0);
      check("get_transcript view-model fixture (startMs)", vmOut.length === 1 && vmOut[0].start === 5 && vmOut[0].end === 8 && vmOut[0].text === "New model text", JSON.stringify(vmOut));
      const vmTextOut = [];
      sandbox4.__collect({ transcriptSegmentViewModel: { timestampText: "0:07", text: { content: "Seven seconds in" } } }, vmTextOut, 0);
      check("get_transcript view-model fixture (timestampText)", vmTextOut.length === 1 && vmTextOut[0].start === 7 && vmTextOut[0].text === "Seven seconds in", JSON.stringify(vmTextOut));
      const genericOut = [];
      sandbox4.__collect({ startMs: "9000", snippet: { runs: [{ text: "Generic node caption" }] } }, genericOut, 0);
      check("get_transcript generic timestamp node fixture", genericOut.length === 1 && genericOut[0].start === 9 && genericOut[0].text === "Generic node caption", JSON.stringify(genericOut));
    }
  }
  check("popup wires transcript-panel tier", popupSrc.includes("transcript-panel") && popupSrc.includes("harvestTranscriptPanel"));
  check("popup tier2 sends visitor-id headers", popupSrc.includes("X-Goog-Visitor-Id") && popupSrc.includes("X-YouTube-Client-Name"));
  check("overlay keeps panel harvest subtle", readExt("overlay.css").includes("doomfilter-transcript-harvest"));
  check("background consumes deepfake NDJSON stream", backgroundSrc.includes("/analyze-deepfake/stream") && backgroundSrc.includes("readDeepfakeStream"));
}

// Scoped transcript slicing for cross-modal fact-check (content.js helper).
{
  const sliceStart = contentSrc.indexOf("function sliceTranscriptWindow");
  check("content defines sliceTranscriptWindow", sliceStart !== -1);
  if (sliceStart !== -1) {
    const sliceEnd = contentSrc.indexOf("\n  function ", sliceStart + 10);
    const sandbox5 = {};
    vm.createContext(sandbox5);
    vm.runInContext(contentSrc.slice(sliceStart, sliceEnd) + "\nthis.__slice = sliceTranscriptWindow;", sandbox5);
    const segs = [
      { start: 0, end: 2, text: "alpha" },
      { start: 8, end: 11, text: "bravo" },
      { start: 15, end: 17, text: "charlie" },
      { start: 30, end: 32, text: "delta" }
    ];
    const sliced = sandbox5.__slice(segs, 0, 24);
    check("sliceTranscriptWindow keeps cushion window", sliced.length === 3 && sliced[2].text === "charlie", JSON.stringify(sliced));
    const many = Array.from({ length: 80 }, (_, i) => ({ start: i * 2, end: i * 2 + 1, text: "seg" + i }));
    const capped = sandbox5.__slice(many, 0, 1000);
    check("sliceTranscriptWindow caps at 60 segments", capped.length === 60, String(capped.length));
  }
  check("studio has default-ON + Fact-Check chip", contentSrc.includes("+ Fact-Check") && contentSrc.includes("includeFactCheck: true"));
  check("content harvests scoped transcript for deepfake payload", contentSrc.includes("harvestScopedTranscript") && contentSrc.includes("payload.include_factcheck"));
  check("popup renders semantic fact-check context", popupSrc.includes("renderSemanticCheck") && popupSrc.includes("forensicSemantic"));
}

// Doomsday two-zone popup + on-video reveal hooks.
{
  check("popup has two-zone hero/body structure", popupHtml.includes("df-hero") && popupHtml.includes("df-body"));
  check("popup phase machine wired (idle/scanning/result)", popupHtml.includes('data-phase="idle"') && popupSrc.includes("setPopupPhase"));
  check("primary actions relabeled", popupHtml.includes("Scan the facts") && popupHtml.includes("Deepfake Detection"));
  const harvestCss = readExt("overlay.css");
  check("transcript harvest parks panel offscreen (fixed 1px)",
    harvestCss.includes("doomfilter-transcript-harvest") && harvestCss.includes("width: 1px"));
  check("circular scan sticker wired", contentSrc.includes("doomfilter-scan-sticker") && harvestCss.includes("doomfilter-scan-sticker") === false || contentSrc.includes("doomfilter-scan-sticker-img"));
  check("checkpoint FLIP reveal hooks present", contentSrc.includes("playCheckpointReveal") && contentSrc.includes("doomfilter-checkpoint-takeover") && contentSrc.includes("translate3d("));
  check("edge dock pill wired", contentSrc.includes("doomfilter-edge-tab") && contentSrc.includes("edgeDockActivate"));
  check("badge_tag rendered in popup + marker tooltip", popupSrc.includes("badge_tag") && contentSrc.includes("badge_tag"));
}

// SafeLink rebuild: unified bloom, spotless bar, drawer, dock, card, transcript.
{
  const popupCss = readExt("popup.css");
  const overlayCss = readExt("overlay.css");
  const iconSvg = readExt("assets/icon.svg");
  const iconMark = readExt("assets/icon-mark.svg");
  const requiredIds = [
    "doomLightningOverlay", "app", "heroCard", "healthPill", "healthLabel", "floatBtn", "advancedToggle",
    "activeTabLabel", "platformPill", "tabUrl", "scanBtn", "scanProgress", "deepfakeBtn", "deepfakeProgress",
    "statusPanel", "statusTitle", "statusDetail", "haloImg", "heroVerdictTitle", "heroVerdictSummary",
    "toggleRow", "toggleTitle", "autoPauseToggle", "toggleState", "readyHint", "pipelineFeed", "pipelineLog",
    "resultChips", "forensicsPanel", "faceDot", "faceIntegrityValue", "lipDot", "lipSyncValue", "forensicsState",
    "forensicPlain", "forensicTags", "modelBreakdown", "forensicSemantic", "verdictReportPanel",
    "verdictSummaryPill", "verdictReportList", "advancedPanel", "apiKeyInput", "audioFileInput", "audioCheckResult"
  ];
  const missingIds = requiredIds.filter((id) => !popupHtml.includes(`id="${id}"`));
  check("all legacy popup IDs preserved", missingIds.length === 0, missingIds.join(","));
  check("hero initial tone is data-tone emerald", popupHtml.includes('data-tone="emerald"'));
  const heroBarSlice = popupHtml.slice(popupHtml.indexOf("df-hero-bar"), popupHtml.indexOf("df-hero-idle"));
  check("health pill moved into drawer, hero bar spotless", !heroBarSlice.includes('id="healthPill"') &&
    popupHtml.slice(popupHtml.indexOf('id="advancedPanel"')).includes('id="healthPill"') &&
    popupCss.includes(".health-dot {\n  width: 7px;"));
  check("unified 270px diagonal clover bloom (clipped reverse gradient, spin)",
    popupHtml.includes("df-bloom-svg") && popupHtml.includes('viewBox="0 0 270 270"') &&
    popupHtml.includes('id="dfBloomRevGrad"') && popupHtml.includes('id="dfCloverClip"') && popupCss.includes("doomBloomSpin"));
  check("hero heights 248/524/284", popupCss.includes('[data-phase="idle"] .df-hero { height: 248px; }') &&
    popupCss.includes('[data-phase="scanning"] .df-hero { height: 524px; }') &&
    popupCss.includes('[data-phase="result"] .df-hero { height: 284px; }'));
  check("dark-mode hero gradients exact (rich emerald + vivid crimson)",
    popupCss.includes("linear-gradient(180deg, #064E3B 0%, #047857 42%, #059669 76%, #10B981 100%)") &&
    popupCss.includes("linear-gradient(180deg, #9F1239 0%, #BE123C 42%, #E11D48 78%, #FB7185 100%)") &&
    popupCss.includes("background: #07090B") && popupCss.includes("color: #F5F5F7"));
  check("idle pills opaque 44px radius13, disabled only softens ink", popupCss.includes("height: 44px") &&
    popupCss.includes("border-radius: 13px") && popupCss.includes(".df-primary-btn:disabled { opacity: 1;") &&
    popupCss.includes("color: #9CA3AF"));
  check("result badge aura 86px feathered + white capsule 30px on obsidian bar", popupCss.includes("width: 86px") &&
    popupCss.includes("radial-gradient(circle, rgba(255, 255, 255, 0.34)") &&
    popupCss.includes("background: #0B0E12") && popupCss.includes("height: 30px"));
  check("dark dock + on-video card glass tokens", overlayCss.includes("rgba(10, 12, 16, 0.90)") && overlayCss.includes("blur(18px)"));
  check("preview wireframe fallback + quiet platform text", popupHtml.includes("df-wireframe") && popupCss.includes(".df-wire-bar") && popupCss.includes("#previewLabel { margin: 14px 4px 8px; }"));
  check("verdict lines nowrap ellipsis", popupCss.includes("#heroVerdictTitle") && popupCss.includes("#heroVerdictSummary") && popupCss.includes("text-overflow: ellipsis"));
  check("button reparent slots wired", popupHtml.includes('id="scanSlot"') && popupHtml.includes('id="scanCancelSlot"') &&
    popupHtml.includes('id="resultActionSlot"') && popupSrc.includes("scanCancelSlot") && popupSrc.includes("resultActionSlot"));
  check("youtube preview thumbnail wired", popupSrc.includes("i.ytimg.com/vi/") && popupHtml.includes('id="videoPreviewImg"'));
  check("chips stagger 55ms", popupSrc.includes("index * 55"));
  check("setHeroTone replaces data-theme", popupSrc.includes("setHeroTone") && popupSrc.includes('dataset.tone') && !popupSrc.includes("dataset.theme"));
  const drawerIdx = popupHtml.indexOf('id="advancedPanel"');
  const drawerSlice = drawerIdx === -1 ? "" : popupHtml.slice(drawerIdx, popupHtml.indexOf("</main>"));
  check("drawer houses toggle/pipeline/breakdown/semantic/api/audio",
    ["autoPauseToggle", "pipelineLog", "modelBreakdown", "forensicSemantic", "apiKeyInput", "audioFileInput"]
      .every((id) => drawerSlice.includes(`id="${id}"`)));
  const forensicsIdx = popupHtml.indexOf('id="forensicsPanel"');
  const forensicsSlice = forensicsIdx === -1 ? "" : popupHtml.slice(forensicsIdx, drawerIdx === -1 ? undefined : drawerIdx);
  check("forensics body keeps metrics/tags, breakdown moved out",
    ["faceDot", "lipSyncValue", "forensicTags"].every((id) => forensicsSlice.includes(`id="${id}"`)) &&
    !forensicsSlice.includes('id="modelBreakdown"'));
  check("forensics panel hidden until deepfake runs",
    /id="forensicsPanel"[^>]*\bhidden\b/.test(popupHtml) && popupSrc.includes("setForensicsVisible"));
  check("glossy obsidian squircle + plump capsule bloom + mark",
    iconSvg.includes('viewBox="0 0 128 128"') && iconSvg.includes('rx="32"') &&
    iconSvg.includes("#34343A") && iconSvg.includes("#18181C") && iconSvg.includes('id="dfRim"') &&
    iconSvg.includes('r="4.2"') && iconSvg.includes("M52 34 A12 12") && iconMark.includes("dfPetalMark"));
  const warResources = ((manifest.web_accessible_resources || [])[0] || {}).resources || [];
  check("icon svgs web-accessible for dock img", warResources.includes("assets/icon.svg") && warResources.includes("assets/icon-mark.svg"));
  check("dock tip text is platform shortcut only", contentSrc.includes("Ctrl J") && contentSrc.includes("\\u2318 J") && !contentSrc.includes("\\u2318J DoomFilter"));
  check("keydown shortcut guarded in editables", contentSrc.includes("isContentEditable") && contentSrc.includes("event.repeat"));
  const dockTabSlice = overlayCss.slice(overlayCss.indexOf(".doomfilter-edge-tab {"), overlayCss.indexOf(".doomfilter-edge-tip {"));
  check("edge dock 56px dark-glass tab with 34px img", dockTabSlice.includes("width: 56px") && dockTabSlice.includes("background: rgba(10, 12, 16, 0.90)") && overlayCss.includes(".doomfilter-edge-tab-img {\n  width: 34px"));
  const tipSlice = overlayCss.slice(overlayCss.indexOf(".doomfilter-edge-tip {"), overlayCss.indexOf(".doomfilter-edge-tab:hover .doomfilter-edge-tip"));
  check("edge tip #4B4E53 pill with caret", tipSlice.includes("background: #4B4E53") && tipSlice.includes(".doomfilter-edge-tip::after"));
  const cardSlice = overlayCss.slice(overlayCss.indexOf(".doomfilter-card {"), overlayCss.indexOf("@keyframes doomfilter-card-in"));
  check("overlay card anchored 14px, capped width, wraps anywhere",
    cardSlice.includes("top: 14px") && cardSlice.includes("right: 14px") &&
    cardSlice.includes("min(348px, calc(100% - 28px))") && cardSlice.includes("overflow-wrap: anywhere"));
  check("overlay sticker-wrap inside card bounds", !overlayCss.includes("top: -22px") && overlayCss.includes("top: 10px"));
  const harvestIdx = popupSrc.indexOf("async function harvestTranscriptPanel");
  const harvestSlice = harvestIdx === -1 ? "" : popupSrc.slice(harvestIdx, harvestIdx + 7000);
  const closeIdx = harvestSlice.indexOf('querySelectorAll(');
  const settleIdx = harvestSlice.indexOf("setTimeout(resolve, 120)");
  const removeIdx = harvestSlice.indexOf("hideStyle.remove()");
  check("transcript harvest hides style, closes all, settles, then unhides",
    harvestSlice.includes("doomfilter-hide-transcript-style") &&
    harvestSlice.includes('setAttribute("visibility", "ENGAGEMENT_PANEL_VISIBILITY_HIDDEN")') &&
    closeIdx !== -1 && settleIdx > closeIdx && removeIdx > settleIdx);
}

// Instant scan launch, conditional stickers, FBI HUD wiring.
{
  const scanStart = popupSrc.indexOf("async function handleScanClick()");
  const scanEnd = popupSrc.indexOf("async function handleScanClickDirect", scanStart);
  const scanFn = scanStart === -1 ? "" : popupSrc.slice(scanStart, scanEnd === -1 ? undefined : scanEnd);
  const phaseIdx = scanFn.indexOf('setPopupPhase("scanning")');
  const firstAwaitIdx = scanFn.indexOf("await ensureContentScript") !== -1 ? scanFn.indexOf("await ensureContentScript") : scanFn.indexOf("await ");
  check("scanBtn flips to scanning synchronously before any await",
    phaseIdx !== -1 && firstAwaitIdx !== -1 && phaseIdx < firstAwaitIdx &&
    scanFn.includes('setHeroTone("emerald")') && scanFn.includes('"Scanning video..."'));
  check("scan launch in-flight guard + abort path wired",
    scanFn.includes("scanLaunchInFlight") && scanFn.includes("launchAborted") && popupSrc.includes("revertScanLaunch"));
  check("DOOMFILTER_SCAN_STARTED fired non-blocking on scan click", scanFn.includes("notifyScanStarted(tab)"));
  check("content mounts scan pill on SCAN_STARTED and clears on SCAN_ENDED",
    contentSrc.includes('"DOOMFILTER_SCAN_STARTED"') && contentSrc.includes('"DOOMFILTER_SCAN_ENDED"') &&
    contentSrc.includes("removeScanPill()"));
  const stickersSrc = readExt("stickers.js");
  check("stickers.js catalogues conditional png files",
    stickersSrc.includes('VERIFIED: "verified_custom.png"') &&
    stickersSrc.includes('NOT_VERIFIED: "not_verified_custom.png"') &&
    stickersSrc.includes('SCANNING: "doom_real.png"'));
  check("content routes verified/not-verified conditionals + scan badge",
    contentSrc.includes("buildConditionalStickerNode") && contentSrc.includes("stickerStateForVerdict") &&
    contentSrc.includes("assets/stickers/doom_real.png"));
  check("OpenCvHud wired (start on analyze, step feed, result lock, toggle)",
    contentSrc.includes("DoomFilterOpenCvHud") && contentSrc.includes("startOpenCvHud(video, cropBox)") &&
    contentSrc.includes("openCvHudUpdateFromSteps") && contentSrc.includes("openCvHudSetResult") &&
    contentSrc.includes("toggleOpenCvHud"));
  check("OpenCvHud zero-fallback: explicit errors, no fake-box tracking",
    !contentSrc.includes("FaceDetector") && contentSrc.includes("OPENCV_HUD_CROSS_ORIGIN_ERROR") &&
    contentSrc.includes("OPENCV TRACKER ERROR") && contentSrc.includes("OPENCV_HUD_LERP_ALPHA = 0.28"));
  check("OpenCvHud minimal: numbers strip only, no REC/telemetry card/glow/crosshair",
    contentSrc.includes("doomfilter-opencv-strip") && contentSrc.includes("openCvHudUpdateStrip") &&
    !contentSrc.includes("LIVE OPENCV TRACKING") && !contentSrc.includes("DOOM CHECK // FACE TRACK") &&
    !contentSrc.includes("shadowBlur") && !contentSrc.includes("cxTick") &&
    readExt("overlay.css").includes(".doomfilter-opencv-strip") && readExt("overlay.css").includes("bottom: 54px"));
  check("verbose result card suppressed while tracking (pending reveal on stop)",
    contentSrc.includes("pendingResultCard"));
  check("OpenCvHud port pump is single-in-flight and paused-aware",
    contentSrc.includes('"doomfilter-opencv-track"') && contentSrc.includes("openCvHudSendFrame") &&
    contentSrc.includes("!video.paused"));
  const navSlice = contentSrc.slice(contentSrc.indexOf("function handleNavigationSignal"), contentSrc.indexOf("function handleNavigationSignal") + 300);
  check("OpenCvHud stops on navigation and Escape",
    navSlice.includes("stopOpenCvHud()") && contentSrc.includes('event.key === "Escape" && state.opencvHud'));
  check("background relays OpenCV tracking port with disconnect close",
    backgroundSrc.includes('"doomfilter-opencv-track"') && backgroundSrc.includes("/track-opencv/init") &&
    backgroundSrc.includes("/track-opencv/update") && backgroundSrc.includes("/track-opencv/close") &&
    backgroundSrc.includes("onDisconnect"));
  check("background forwards structured deepfake steps (model/score/face_boxes)",
    backgroundSrc.includes("step.model") && backgroundSrc.includes("event.face_boxes"));
}

console.log(`extension_harness: ${passes} passed, ${failures} failed`);
process.exit(failures ? 1 : 0);
