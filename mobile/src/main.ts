import { invoke } from "@tauri-apps/api/core";
import { getCurrent, onOpenUrl } from "@tauri-apps/plugin-deep-link";
import { renderHome } from "./screens/home";
import type { HomeRefs } from "./screens/home";
import {
  initBreakdownDial,
  renderBreakdownHistory as renderHistory,
  renderBreakdownScan as renderScan,
} from "./screens/breakdown";
import type { BreakdownRefs } from "./screens/breakdown";
import {
  checkHealth,
  getPendingSharedUrl,
  loadSettings,
  parseDeepfakeSummary,
  saveSettings,
  setPendingSharedUrl,
  startDeepfakeStream,
  startFactcheckStream,
} from "./lib/backend";
import { h, svgEl } from "./lib/dom";
import { createPlayer } from "./screens/player";
import type { PlayerRefs } from "./screens/player";
import { countsFromTriggers, loadHistory, saveHistory, upsertScan } from "./lib/store";
import type { BackendSettings, FactStreamEvent, RawTrigger, StoredScan } from "./lib/types";
import { detectAspect, extractFirstUrl, platformOf, youtubeVideoId } from "./lib/url";
import "./styles/tokens.css";
import "./styles/app.css";

type ScreenName = "home" | "breakdown" | "player";

interface BridgeWindow {
  __doomcheckPendingSharedUrl?: string;
  DoomCheckBridge?: { setScreenOrientation?: (value: string) => void };
}

const settings: BackendSettings = loadSettings();
let history: StoredScan[] = loadHistory();
let activeFilter: string | null = null;
let currentScan: StoredScan | null = null;
let scanSeq = 0;

const appRoot = document.getElementById("app");
if (!appRoot) throw new Error("missing #app root");

// ---------------------------------------------------------------------------
// Skeleton DOM (built with DOM APIs only)
// ---------------------------------------------------------------------------

function circleBtn(label: string, glyph: string): HTMLButtonElement {
  const btn = h("button", { class: "circle-btn", type: "button", ariaLabel: label, text: glyph });
  return btn;
}

// Home
const homeDate = h("span", { class: "home-date" });
const homeStatus = h("span", { class: "home-status", text: "Checking backend…" });
const dateWrap = h("div", { class: "home-datewrap" }, [homeDate, homeStatus]);
const pasteBtn = h("button", { class: "home-paste-btn", type: "button", text: "+ Paste link" });
const homeTop = h("div", { class: "home-top" }, [dateWrap, pasteBtn]);
const homeCount = h("p", { class: "home-count-sub", text: "0 videos checked" });
const homeTitle = h("h1", { class: "home-title" }, ["Doom Check", h("br"), "Verify claims"]);
const titleCol = h("div", {}, [homeTitle, homeCount]);
const settingsBtn = circleBtn("Server settings", "⚙");
const homeTitleRow = h("div", { class: "home-title-row" }, [titleCol, settingsBtn]);

const spotImg = h("img", { class: "spot-img", alt: "" });
const spotEmptyIcon = h("div", { class: "spotlight-empty-icon", text: "◆", ariaLabel: "DoomCheck" });
const spotInput = h("input", { type: "text", placeholder: "Paste a YouTube, Instagram or X link…" });
const spotSubmit = h("button", { type: "submit", text: "Scan" });
const spotForm = h("form", { class: "spotlight-form" }, [spotInput, spotSubmit]);
const spotlight = h("div", { class: "home-spotlight" }, [
  spotImg,
  h("div", { class: "spotlight-fade" }),
  spotEmptyIcon,
  spotForm,
]);
const homeHero = h("div", { class: "home-hero" }, [homeTop, homeTitleRow, spotlight]);

const latestTitle = h("h2", { text: "Quick Check" });
const latestReopen = circleBtn("Reopen latest scan", "↗");
const sheetHead = h("div", { class: "sheet-head" }, [latestTitle, latestReopen]);
const verifiedCount = h("strong", { class: "bento-count", text: "0" });
const verifiedPct = h("span", { class: "bento-label", text: "Verified" });
const flaggedCount = h("strong", { class: "bento-count", text: "0" });
const flaggedPct = h("span", { class: "bento-label", text: "Flagged" });
const bentoRow = h("div", { class: "bento-row" }, [
  h("div", { class: "bento-card is-verified" }, [verifiedCount, verifiedPct]),
  h("div", { class: "bento-card is-flagged" }, [flaggedCount, flaggedPct]),
]);
const tiltCluster = h("div", { class: "tilt-cluster" });
const carouselTrack = h("div", { class: "carousel-track" });
const carouselPrev = circleBtn("Previous videos", "‹");
const carouselNext = circleBtn("Next videos", "›");
const carouselRow = h("div", { class: "carousel-row" }, [carouselPrev, carouselTrack, carouselNext]);
const viewHistoryBtn = h("button", { class: "sheet-link", type: "button", text: "View History →" });
const homeSheet = h("section", { class: "home-sheet" }, [
  sheetHead,
  bentoRow,
  tiltCluster,
  carouselRow,
  viewHistoryBtn,
]);
const screenHome = h("section", { class: "screen", id: "screen-home" }, [homeHero, homeSheet]);

// Breakdown
const breakdownBackBtn = circleBtn("Back", "←");
const backWrap = h("div", { class: "back-wrap" }, [breakdownBackBtn, h("span", { text: "Back" })]);
const platformBadge = h("span", { class: "platform-badge", text: "?" });
const platformName = h("strong", { class: "platform-name", text: "—" });
const platformSub = h("span", { class: "platform-sub", text: "" });
const platformWrap = h("div", { class: "platform-wrap" }, [h("div", {}, [platformName, platformSub]), platformBadge]);
const breakdownTopbar = h("div", { class: "topbar-back" }, [backWrap, platformWrap]);
const breakdownTitle = h("h2", { text: "Truth Score" });
const breakdownSub = h("p", { text: "Latest completed scan" });
const menuBtn = circleBtn("Scan actions", "…");
const menuRescan = h("button", { type: "button", text: "Re-scan" });
const menuDeepfake = h("button", { type: "button", text: "Deepfake Analysis" });
const menuClear = h("button", { type: "button", text: "Clear History", class: "is-danger" });
const breakdownMenu = h("div", { class: "breakdown-menu", hidden: true }, [menuRescan, menuDeepfake, menuClear]);
const breakdownHead = h("div", { class: "breakdown-head" }, [
  h("div", {}, [breakdownTitle, breakdownSub]),
  menuBtn,
  breakdownMenu,
]);
const dialSvg = svgEl("svg", { viewBox: "0 0 238 238", "aria-hidden": "true" }) as unknown as SVGSVGElement;
const dialPct = h("strong", { text: "--%" });
const dialLabel = h("span", { text: "No claims" });
const dialCenter = h("div", { class: "dial-center" }, [dialPct, dialLabel]);
const dialWrap = h("div", { class: "dial-wrap" }, [dialSvg, dialCenter]);
const breakdownRows = h("div", {});
const historyList = h("div", { hidden: true });
const breakdownSheet = h("section", { class: "breakdown-sheet" }, [breakdownRows, historyList]);
const screenBreakdown = h("section", { class: "screen", id: "screen-breakdown", hidden: true }, [
  breakdownTopbar,
  breakdownHead,
  dialWrap,
  breakdownSheet,
]);

// Player
const playerBackBtn = circleBtn("Back", "←");
const playerTitle = h("strong", { text: "" });
const playerSub = h("span", { text: "" });
const playerTitleWrap = h("div", { class: "player-titlewrap" }, [playerTitle, playerSub]);
const playerRotateBtn = circleBtn("Rotate player", "⤢");
const playerCloseBtn = circleBtn("Close player", "×");
const playerTop = h("div", { class: "player-top" }, [
  playerBackBtn,
  playerTitleWrap,
  playerRotateBtn,
  playerCloseBtn,
]);
const playerIframe = h("iframe", {
  title: "Video player",
});
playerIframe.setAttribute("allow", "autoplay; encrypted-media; fullscreen; picture-in-picture");
playerIframe.setAttribute("allowfullscreen", "");
const fallbackMsg = h("p", { text: "" });
const fallbackLink = h("a", { text: "Open in browser", href: "#", target: "_blank", rel: "noopener noreferrer" });
const playerFallback = h("div", { class: "player-fallback", hidden: true }, [fallbackMsg, fallbackLink]);
const playerFrame = h("div", { class: "player-frame" }, [playerIframe, playerFallback]);
const playerStage = h("div", { class: "player-stage", dataset: { aspect: "horizontal" } }, [playerFrame]);
const sparkSvg = svgEl("svg", { "aria-hidden": "true" }) as unknown as SVGSVGElement;
const sparkTooltip = h("div", { class: "spark-tooltip", hidden: true });
const sparkWrap = h("div", { class: "spark-wrap" }, [sparkSvg, sparkTooltip]);
const timelineTrack = h("div", { class: "timeline-track" });
const timelineBar = h("div", { class: "timeline-bar" }, [timelineTrack]);
const ringBg = svgEl("circle", { cx: "28", cy: "28", r: "26", fill: "none", stroke: "rgba(255,255,255,0.12)", "stroke-width": "5" });
const ringFg = svgEl("circle", {
  cx: "28", cy: "28", r: "26", fill: "none", stroke: "#6BBF73", "stroke-width": "5",
  "stroke-linecap": "round", "stroke-dasharray": String(2 * Math.PI * 26), "stroke-dashoffset": String(2 * Math.PI * 26),
}) as unknown as SVGCircleElement;
const ringSvg = svgEl("svg", { viewBox: "0 0 56 56" }) as unknown as SVGSVGElement;
ringSvg.appendChild(ringBg);
ringSvg.appendChild(ringFg);
const ringPct = h("span", { class: "progress-ring-pct", text: "0%" });
const ringWrap = h("div", { class: "progress-ring" }, [ringSvg, ringPct]);
const progressSub = h("span", { text: "Fact-Check Timeline" });
const progressMain = h("div", { class: "progress-main" }, [h("strong", { text: "Fact-Check Timeline" }), progressSub]);
const runDeepfakeBtn = h("button", { class: "pill-btn", type: "button", text: "Run Deepfake Check" });
const progressCard = h("div", { class: "progress-card" }, [ringWrap, progressMain, runDeepfakeBtn]);
const deepfakeVerdict = h("strong", { text: "" });
const deepfakeDetail = h("p", { text: "" });
const deepfakeModels = h("div", { class: "deepfake-models" });
const deepfakeBox = h("div", { class: "deepfake-result", hidden: true }, [
  deepfakeVerdict,
  deepfakeDetail,
  deepfakeModels,
]);
const stepperList = h("ol", { class: "stepper" });
const playerSheet = h("section", { class: "player-sheet" }, [progressCard, deepfakeBox, stepperList]);
const toastBadge = h("strong", { text: "" });
const toastCloseBtn = h("button", { class: "toast-close", type: "button", text: "×", ariaLabel: "Dismiss checkpoint" });
const toastHead = h("div", { class: "toast-head" }, [toastBadge, toastCloseBtn]);
const toastText = h("p", { text: "" });
const toastSource = h("a", { class: "toast-source", text: "Source", href: "#", target: "_blank", rel: "noopener noreferrer", hidden: true });
const checkpointToast = h("div", { class: "toast", hidden: true }, [toastHead, toastText, toastSource]);
const screenPlayer = h("section", { class: "screen player-screen", id: "screen-player", hidden: true }, [
  playerTop,
  playerStage,
  sparkWrap,
  timelineBar,
  playerSheet,
  checkpointToast,
]);

// Modals
const settingsUrlInput = h("input", { type: "text", placeholder: "http://127.0.0.1:8000" });
const settingsKeyInput = h("input", { type: "password", placeholder: "Optional API key" });
const settingsModal = h("div", { class: "modal-backdrop", hidden: true }, [
  h("div", { class: "modal-card" }, [
    h("h3", { text: "Backend server" }),
    h("label", { text: "Backend URL" }),
    settingsUrlInput,
    h("label", { text: "API Key (optional)" }),
    settingsKeyInput,
    h("p", {
      class: "modal-hint",
      text: "USB testing: adb reverse tcp:8000 tcp:8000, then use http://127.0.0.1:8000. On Wi-Fi, use your Mac LAN address (e.g. http://192.168.1.20:8000) and run scripts/run_backend_mobile.sh.",
    }),
    h("div", { class: "modal-actions" }, [
      h("button", { class: "pill-btn", id: "settingsCancelBtn", type: "button", text: "Cancel" }),
      h("button", { class: "pill-btn is-primary", id: "settingsSaveBtn", type: "button", text: "Save" }),
    ]),
  ]),
]);
const pasteTextarea = h("textarea", { placeholder: "Paste a YouTube, Instagram or X link…" });
const pasteModal = h("div", { class: "modal-backdrop", hidden: true }, [
  h("div", { class: "modal-card" }, [
    h("h3", { text: "Paste link" }),
    pasteTextarea,
    h("div", { class: "modal-actions" }, [
      h("button", { class: "pill-btn", id: "pasteCancelBtn", type: "button", text: "Cancel" }),
      h("button", { class: "pill-btn is-primary", id: "pasteScanBtn", type: "button", text: "Scan now" }),
    ]),
  ]),
]);

appRoot.appendChild(screenHome);
appRoot.appendChild(screenBreakdown);
appRoot.appendChild(screenPlayer);
appRoot.appendChild(settingsModal);
appRoot.appendChild(pasteModal);

const homeRefs: HomeRefs = {
  dateEl: homeDate,
  statusEl: homeStatus,
  countSubEl: homeCount,
  spotImg: spotImg as HTMLImageElement,
  spotForm,
  spotInput: spotInput as HTMLInputElement,
  latestTitleEl: latestTitle,
  verifiedCountEl: verifiedCount,
  verifiedPctEl: verifiedPct,
  flaggedCountEl: flaggedCount,
  flaggedPctEl: flaggedPct,
  tiltClusterEl: tiltCluster,
  carouselTrackEl: carouselTrack,
};
const breakdownRefs: BreakdownRefs = {
  dialSvg,
  dialWrap,
  dialPctEl: dialPct,
  dialLabelEl: dialLabel,
  titleEl: breakdownTitle,
  subEl: breakdownSub,
  platformBadgeEl: platformBadge,
  platformNameEl: platformName,
  platformSubEl: platformSub,
  rowsEl: breakdownRows,
  historyEl: historyList,
  menuEl: breakdownMenu,
};
const playerRefs: PlayerRefs = {
  stageEl: playerStage,
  frameEl: playerFrame,
  iframeEl: playerIframe as HTMLIFrameElement,
  fallbackEl: playerFallback,
  fallbackMsgEl: fallbackMsg,
  fallbackLinkEl: fallbackLink as HTMLAnchorElement,
  titleEl: playerTitle,
  subEl: playerSub,
  rotateBtn: playerRotateBtn,
  sparkSvg,
  sparkTooltipEl: sparkTooltip,
  timelineTrackEl: timelineTrack,
  stepperEl: stepperList as HTMLOListElement,
  progressSubEl: progressSub,
  ringFgEl: ringFg,
  ringPctEl: ringPct,
  deepfakeBoxEl: deepfakeBox,
  deepfakeVerdictEl: deepfakeVerdict,
  deepfakeDetailEl: deepfakeDetail,
  deepfakeModelsEl: deepfakeModels,
  toastEl: checkpointToast,
  toastBadgeEl: toastBadge,
  toastTextEl: toastText,
  toastSourceEl: toastSource as HTMLAnchorElement,
  toastCloseBtn,
};

// ---------------------------------------------------------------------------
// Screen navigation + rendering
// ---------------------------------------------------------------------------

function showScreen(name: ScreenName): void {
  screenHome.hidden = name !== "home";
  screenBreakdown.hidden = name !== "breakdown";
  screenPlayer.hidden = name !== "player";
}

function latestScan(): StoredScan | null {
  return history[0] ?? null;
}

function renderHomeNow(): void {
  renderHome(
    homeRefs,
    {
      dateLabel: new Date().toLocaleDateString(undefined, {
        weekday: "short",
        month: "short",
        day: "numeric",
      }),
      healthLabel: healthLabelText,
      healthOk: healthOk,
      history,
      latest: latestScan(),
      activeFilter,
    },
    {
      onOpenScan: (scan) => openStoredScan(scan),
      onSubmitUrl: (raw) => void openScanUrl(raw),
      onViewHistory: () => {
        renderHistory(breakdownRefs, history, breakdownCallbacks);
        showScreen("breakdown");
      },
      onFilterChange: (filter) => {
        activeFilter = filter;
        renderHomeNow();
      },
    },
  );
  spotEmptyIcon.hidden = Boolean(latestScan()?.videoId);
  spotImg.hidden = false;
}

let healthLabelText = "Checking backend…";
let healthOk = false;

async function refreshHealth(): Promise<void> {
  const health = await checkHealth(settings);
  if (health && health.status === "ok") {
    healthOk = true;
    healthLabelText = settings.backendUrl.includes("127.0.0.1") || settings.backendUrl.includes("localhost")
      ? "Connected · Local"
      : "Connected · LAN";
  } else {
    healthOk = false;
    healthLabelText = "Backend offline";
  }
  renderHomeNow();
}

function openStoredScan(scan: StoredScan): void {
  currentScan = scan;
  playerHandle.open(scan);
  showScreen("player");
  renderScan(breakdownRefs, scan, false);
}

// ---------------------------------------------------------------------------
// Scan orchestration
// ---------------------------------------------------------------------------

function mergeTriggers(existing: RawTrigger[], incoming: RawTrigger[]): RawTrigger[] {
  const byId = new Map<string, RawTrigger>();
  for (const t of existing) byId.set(t.id, t);
  for (const t of incoming) byId.set(t.id, t);
  return Array.from(byId.values()).sort((a, b) => a.trigger_sec - b.trigger_sec);
}

function finalizeScan(scan: StoredScan): StoredScan {
  const counts = countsFromTriggers(scan.triggers);
  const finished: StoredScan = {
    ...scan,
    verifiedCount: counts.verified,
    flaggedCount: counts.flagged,
    misleadingCount: counts.misleading,
    totalCount: counts.total,
    scorePct: counts.scorePct,
    verdictLabel:
      counts.scorePct === null
        ? "Scanned"
        : counts.scorePct >= 80
          ? "Authentic"
          : counts.scorePct >= 50
            ? "Mixed"
            : "Flagged",
    checkedAt: Date.now(),
  };
  history = upsertScan(history, finished);
  saveHistory(history);
  currentScan = finished;
  renderHomeNow();
  return finished;
}

async function openScanUrl(raw: string, titleHint?: string): Promise<void> {
  const extracted = extractFirstUrl(raw) ?? raw.trim();
  if (!extracted) return;
  const platform = platformOf(extracted);
  const videoId = youtubeVideoId(extracted);
  const seq = ++scanSeq;
  const scan: StoredScan = {
    id: extracted,
    url: extracted,
    title: titleHint && titleHint.trim() ? titleHint.trim() : extracted,
    platform,
    videoId,
    aspect: detectAspect(extracted),
    checkedAt: Date.now(),
    verifiedCount: 0,
    flaggedCount: 0,
    misleadingCount: 0,
    totalCount: 0,
    scorePct: null,
    verdictLabel: "Scanning",
    triggers: [],
  };
  currentScan = scan;
  playerHandle.open(scan);
  showScreen("player");
  renderScan(breakdownRefs, scan, true);

  let sawDone = false;
  const onEvent = (event: FactStreamEvent): void => {
    if (seq !== scanSeq) return;
    if (event.type === "part" || event.type === "part_ready") {
      if (event.triggers.length > 0) {
        scan.triggers = mergeTriggers(scan.triggers, event.triggers);
        playerHandle.addTriggers(event.triggers);
        renderScan(breakdownRefs, scan, true);
      }
      return;
    }
    if (event.type === "done") {
      sawDone = true;
      const finished = finalizeScan(scan);
      playerHandle.setScanning(false);
      renderScan(breakdownRefs, finished, false);
      return;
    }
    if (event.type === "error") {
      playerHandle.setProgressNote("Scan error: " + event.detail);
      playerHandle.setScanning(false);
      renderScan(breakdownRefs, scan, false);
    }
  };
  await startFactcheckStream(settings, extracted, {
    onEvent,
    onError: (message) => {
      if (seq !== scanSeq) return;
      playerHandle.setProgressNote("Scan error: " + message);
      playerHandle.setScanning(false);
    },
  });
  if (seq === scanSeq && !sawDone && scan.triggers.length > 0) {
    const finished = finalizeScan(scan);
    playerHandle.setScanning(false);
    renderScan(breakdownRefs, finished, false);
  }
}

async function runDeepfakeForCurrent(): Promise<void> {
  if (!currentScan) return;
  const targetUrl = currentScan.url;
  const seq = scanSeq;
  playerHandle.setProgressNote("Running deepfake analysis…");
  await startDeepfakeStream(settings, targetUrl, {
    onEvent: (event) => {
      if (seq !== scanSeq) return;
      if (event.type === "step") {
        const scoreText =
          event.stepId === "verdict" ? "" : "";
        void scoreText;
        playerHandle.appendDeepfakeLine(
          (event.stepId || "step").toUpperCase() + " · " + event.status + (event.message ? " · " + event.message : ""),
        );
        return;
      }
      if (event.type === "result") {
        const summary = parseDeepfakeSummary(event.payload);
        playerHandle.showDeepfake(summary);
        playerHandle.setProgressNote("Deepfake analysis complete");
        return;
      }
      if (event.type === "error") {
        playerHandle.setProgressNote("Deepfake error: " + event.detail);
      }
    },
    onError: (message) => {
      if (seq !== scanSeq) return;
      playerHandle.setProgressNote("Deepfake error: " + message);
    },
  });
}

const playerHandle = createPlayer(playerRefs, {
  onBack: () => {
    playerHandle.close();
    if (currentScan) {
      renderScan(breakdownRefs, currentScan, false);
      showScreen("breakdown");
    } else {
      showScreen("home");
    }
  },
  onRotate: (aspect) => {
    const bridge = (window as unknown as BridgeWindow).DoomCheckBridge;
    if (bridge && typeof bridge.setScreenOrientation === "function") {
      bridge.setScreenOrientation(aspect);
    }
  },
  onRunDeepfake: () => void runDeepfakeForCurrent(),
});

const breakdownCallbacks = {
  onOpenScan: (scan: StoredScan) => openStoredScan(scan),
  onRescan: () => {
    breakdownMenu.hidden = true;
    const target = currentScan;
    if (target) void openScanUrl(target.url, target.title);
  },
  onDeepfake: () => {
    breakdownMenu.hidden = true;
    const target = currentScan;
    if (!target) return;
    openStoredScan(target);
    void runDeepfakeForCurrent();
  },
  onClearHistory: () => {
    breakdownMenu.hidden = true;
    history = [];
    saveHistory(history);
    renderHomeNow();
    renderHistory(breakdownRefs, history, breakdownCallbacks);
  },
};

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

function openPasteModal(): void {
  pasteModal.hidden = false;
  pasteTextarea.focus();
}

function closePasteModal(): void {
  pasteModal.hidden = true;
  pasteTextarea.value = "";
}

async function handlePasteLink(): Promise<void> {
  let fromClipboard = "";
  try {
    if (navigator.clipboard && typeof navigator.clipboard.readText === "function") {
      fromClipboard = await navigator.clipboard.readText();
    }
  } catch {
    fromClipboard = "";
  }
  const url = extractFirstUrl(fromClipboard);
  if (url) {
    void openScanUrl(url, fromClipboard.replace(url, "").trim() || undefined);
  } else {
    if (fromClipboard.trim()) pasteTextarea.value = fromClipboard;
    openPasteModal();
  }
}

pasteBtn.addEventListener("click", () => void handlePasteLink());
settingsBtn.addEventListener("click", () => {
  settingsUrlInput.value = settings.backendUrl;
  settingsKeyInput.value = settings.apiKey;
  settingsModal.hidden = false;
});
latestReopen.addEventListener("click", () => {
  const latest = latestScan();
  if (latest) openStoredScan(latest);
});
carouselPrev.addEventListener("click", () => {
  carouselTrack.scrollBy({ left: -90, behavior: "smooth" });
});
carouselNext.addEventListener("click", () => {
  carouselTrack.scrollBy({ left: 90, behavior: "smooth" });
});
viewHistoryBtn.addEventListener("click", () => {
  renderHistory(breakdownRefs, history, breakdownCallbacks);
  showScreen("breakdown");
});
spotForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const value = spotInput.value;
  if (value.trim()) void openScanUrl(value);
});
breakdownBackBtn.addEventListener("click", () => {
  breakdownMenu.hidden = true;
  showScreen("home");
  renderHomeNow();
});
menuBtn.addEventListener("click", () => {
  breakdownMenu.hidden = !breakdownMenu.hidden;
});
menuRescan.addEventListener("click", breakdownCallbacks.onRescan);
menuDeepfake.addEventListener("click", breakdownCallbacks.onDeepfake);
menuClear.addEventListener("click", breakdownCallbacks.onClearHistory);
playerBackBtn.addEventListener("click", () => {
  playerHandle.close();
  if (currentScan) {
    renderScan(breakdownRefs, currentScan, false);
    showScreen("breakdown");
  } else {
    showScreen("home");
  }
});
playerCloseBtn.addEventListener("click", () => {
  playerHandle.close();
  showScreen("home");
  renderHomeNow();
});
playerRotateBtn.addEventListener("click", () => {
  const currentAspect = playerRefs.stageEl.dataset["aspect"] === "vertical" ? "vertical" : "horizontal";
  const next = currentAspect === "horizontal" ? "vertical" : "horizontal";
  playerRefs.stageEl.dataset["aspect"] = next;
  const bridge = (window as unknown as BridgeWindow).DoomCheckBridge;
  if (bridge && typeof bridge.setScreenOrientation === "function") {
    bridge.setScreenOrientation(next);
  }
});
runDeepfakeBtn.addEventListener("click", () => void runDeepfakeForCurrent());

const settingsCancelBtn = document.getElementById("settingsCancelBtn");
const settingsSaveBtn = document.getElementById("settingsSaveBtn");
if (settingsCancelBtn) settingsCancelBtn.addEventListener("click", () => { settingsModal.hidden = true; });
if (settingsSaveBtn) {
  settingsSaveBtn.addEventListener("click", () => {
    settings.backendUrl = settingsUrlInput.value.trim().replace(/\/+$/, "") || settings.backendUrl;
    settings.apiKey = settingsKeyInput.value.trim();
    saveSettings(settings);
    settingsModal.hidden = true;
    void refreshHealth();
  });
}
const pasteCancelBtn = document.getElementById("pasteCancelBtn");
const pasteScanBtn = document.getElementById("pasteScanBtn");
if (pasteCancelBtn) pasteCancelBtn.addEventListener("click", closePasteModal);
if (pasteScanBtn) {
  pasteScanBtn.addEventListener("click", () => {
    const value = pasteTextarea.value;
    closePasteModal();
    if (value.trim()) void openScanUrl(value);
  });
}
pasteModal.addEventListener("click", (event) => {
  if (event.target === pasteModal) closePasteModal();
});
settingsModal.addEventListener("click", (event) => {
  if (event.target === settingsModal) settingsModal.hidden = true;
});

// Shared-URL intake (Android ACTION_SEND bridge + iOS deep link + cold start)
async function handleSharedRaw(raw: string | null | undefined): Promise<void> {
  const url = extractFirstUrl(raw ?? "");
  if (!url) return;
  await setPendingSharedUrl(url);
  void openScanUrl(url, raw && raw !== url ? raw.replace(url, "").trim() || undefined : undefined);
}

window.addEventListener("doomcheck-shared-url", (event) => {
  const detail: unknown = (event as CustomEvent<unknown>).detail;
  if (typeof detail === "string") void handleSharedRaw(detail);
});

async function bootSharedUrl(): Promise<void> {
  try {
    await onOpenUrl((urls) => {
      for (const url of urls) void handleSharedRaw(url);
    });
    const current = await getCurrent();
    if (current) {
      for (const url of current) {
        await handleSharedRaw(url);
        return;
      }
    }
  } catch {
    /* deep-link plugin unavailable (desktop preview): bridge/pending below still apply */
  }
  const bridge = window as unknown as BridgeWindow;
  const fromBridge = bridge.__doomcheckPendingSharedUrl;
  if (typeof fromBridge === "string" && fromBridge) {
    delete bridge.__doomcheckPendingSharedUrl;
    await handleSharedRaw(fromBridge);
    return;
  }
  const pending = await getPendingSharedUrl();
  if (pending) await handleSharedRaw(pending);
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

initBreakdownDial(breakdownRefs);
renderHomeNow();
showScreen("home");
void refreshHealth();
void bootSharedUrl();
