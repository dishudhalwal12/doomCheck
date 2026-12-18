import { clearChildren, h, svgEl } from "../lib/dom";
import type { DeepfakeSummary, RawTrigger, StoredScan } from "../lib/types";
import { formatClock, verdictKindOf } from "../lib/types";
import { detectAspect, instagramReelId, platformLabel, youtubeVideoId } from "../lib/url";

export interface PlayerRefs {
  stageEl: HTMLElement;
  frameEl: HTMLElement;
  iframeEl: HTMLIFrameElement;
  fallbackEl: HTMLElement;
  fallbackMsgEl: HTMLElement;
  fallbackLinkEl: HTMLAnchorElement;
  titleEl: HTMLElement;
  subEl: HTMLElement;
  rotateBtn: HTMLButtonElement;
  sparkSvg: SVGSVGElement;
  sparkTooltipEl: HTMLElement;
  timelineTrackEl: HTMLElement;
  stepperEl: HTMLOListElement;
  progressSubEl: HTMLElement;
  ringFgEl: SVGCircleElement;
  ringPctEl: HTMLElement;
  deepfakeBoxEl: HTMLElement;
  deepfakeVerdictEl: HTMLElement;
  deepfakeDetailEl: HTMLElement;
  deepfakeModelsEl: HTMLElement;
  toastEl: HTMLElement;
  toastBadgeEl: HTMLElement;
  toastTextEl: HTMLElement;
  toastSourceEl: HTMLAnchorElement;
  toastCloseBtn: HTMLButtonElement;
}

export interface PlayerDeps {
  onBack: () => void;
  onRotate: (aspect: "horizontal" | "vertical") => void;
  onRunDeepfake: () => void;
}

export interface PlayerHandle {
  open: (scan: StoredScan) => void;
  close: () => void;
  addTriggers: (triggers: RawTrigger[]) => void;
  setScanning: (scanning: boolean) => void;
  setProgressNote: (text: string) => void;
  showDeepfake: (summary: DeepfakeSummary) => void;
  appendDeepfakeLine: (line: string) => void;
}

interface BridgeWindow {
  DoomCheckBridge?: { setScreenOrientation?: (value: string) => void };
}

const RING_C = 2 * Math.PI * 26;

export function createPlayer(refs: PlayerRefs, deps: PlayerDeps): PlayerHandle {
  let current: StoredScan | null = null;
  let triggers: RawTrigger[] = [];
  let selectedId: string | null = null;
  let durationSec = 0;
  let pollTimer: number | null = null;
  let deepfakeLines: string[] = [];

  function stopPoll(): void {
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function totalDuration(): number {
    if (durationSec > 0) return durationSec;
    let max = 0;
    for (const t of triggers) max = Math.max(max, t.trigger_sec);
    return max > 0 ? max * 1.15 : 60;
  }

  function seek(sec: number): void {
    if (!current) return;
    if (platformOfUrl(current.url) === "youtube") {
      const win = refs.iframeEl.contentWindow;
      if (win) {
        win.postMessage(
          JSON.stringify({ event: "command", func: "seekTo", args: [sec, true] }),
          "https://www.youtube.com",
        );
      }
    }
  }

  function showToast(trigger: RawTrigger): void {
    const kind = verdictKindOf(trigger.verdict);
    refs.toastBadgeEl.textContent = trigger.badge_tag || trigger.verdict.replace(/_/g, " ");
    refs.toastBadgeEl.className = kind === "VERIFIED" ? "is-verified" : "is-flagged";
    refs.toastTextEl.textContent =
      trigger.explanation || trigger.claim || trigger.headline || "Checkpoint";
    const source = trigger.sources && trigger.sources.length > 0 ? trigger.sources[0] : undefined;
    if (source && source.url) {
      refs.toastSourceEl.hidden = false;
      refs.toastSourceEl.href = source.url;
      refs.toastSourceEl.textContent = source.title || "Source";
    } else {
      refs.toastSourceEl.hidden = true;
      refs.toastSourceEl.removeAttribute("href");
    }
    refs.toastEl.hidden = false;
  }

  function selectTrigger(id: string, seekTo: boolean): void {
    selectedId = id;
    const trigger = triggers.find((t) => t.id === id);
    if (!trigger) return;
    if (seekTo) seek(trigger.trigger_sec);
    showToast(trigger);
    renderDots();
    renderStepper();
    renderSpark();
  }

  function renderDots(): void {
    clearChildren(refs.timelineTrackEl);
    const total = totalDuration();
    for (const t of triggers) {
      const kind = verdictKindOf(t.verdict);
      const dot = h("button", {
        class:
          "timeline-dot " +
          (kind === "VERIFIED" ? "is-verified" : "is-flagged") +
          (t.id === selectedId ? " is-selected" : ""),
        type: "button",
        ariaLabel: (t.badge_tag || t.verdict) + " at " + formatClock(t.trigger_sec),
        title: formatClock(t.trigger_sec),
      });
      dot.style.left = String(Math.min(100, Math.max(0, (t.trigger_sec / total) * 100))) + "%";
      dot.addEventListener("click", () => selectTrigger(t.id, true));
      refs.timelineTrackEl.appendChild(dot);
    }
  }

  function renderStepper(): void {
    clearChildren(refs.stepperEl);
    for (const t of triggers) {
      const kind = verdictKindOf(t.verdict);
      const isVerified = kind === "VERIFIED";
      const node = h("span", {
        class: "stepper-node " + (isVerified ? "is-verified" : "is-flagged"),
        text: isVerified ? "\u2713" : "!",
      });
      const summary = t.headline || t.claim || t.badge_tag || t.verdict;
      const subText = t.badge_tag
        ? t.badge_tag + (t.explanation ? " \u00b7 " + t.explanation : "")
        : t.explanation || "";
      const main = h("span", { class: "stepper-main" }, [
        h("span", { class: "stepper-claim", text: summary }),
        h("span", { class: "stepper-sub", text: subText }),
      ]);
      const time = h("span", { class: "stepper-time", text: formatClock(t.trigger_sec) });
      const row = h("button", { class: "stepper-row", type: "button" }, [node, main, time]);
      row.addEventListener("click", () => selectTrigger(t.id, true));
      const li = h("li", {});
      li.appendChild(row);
      refs.stepperEl.appendChild(li);
    }
  }

  function renderSpark(): void {
    clearChildren(refs.sparkSvg);
    refs.sparkSvg.setAttribute("viewBox", "0 0 320 64");
    refs.sparkSvg.setAttribute("preserveAspectRatio", "none");
    if (triggers.length === 0) {
      refs.sparkTooltipEl.hidden = true;
      return;
    }
    const total = totalDuration();
    const points = triggers.map((t) => {
      const kind = verdictKindOf(t.verdict);
      const y = kind === "VERIFIED" ? 14 : kind === "MISLEADING" || kind === "OUT_OF_CONTEXT" ? 32 : 48;
      return { x: Math.min(316, Math.max(4, (t.trigger_sec / total) * 312 + 4)), y, t };
    });
    let d = "M" + String(points[0]?.x ?? 0) + " " + String(points[0]?.y ?? 32);
    for (let i = 1; i < points.length; i += 1) {
      const prev = points[i - 1];
      const cur = points[i];
      if (!prev || !cur) continue;
      const midX = (prev.x + cur.x) / 2;
      d += " Q " + String(prev.x) + " " + String(prev.y) + " " + String(midX) + " " + String((prev.y + cur.y) / 2);
      d += " T " + String(cur.x) + " " + String(cur.y);
    }
    const path = svgEl("path", {
      d,
      fill: "none",
      stroke: "rgba(255, 255, 255, 0.45)",
      "stroke-width": "2",
      "stroke-linecap": "round",
    });
    refs.sparkSvg.appendChild(path);
    for (const p of points) {
      const kind = verdictKindOf(p.t.verdict);
      const circle = svgEl("circle", {
        cx: String(p.x),
        cy: String(p.y),
        r: p.t.id === selectedId ? "6" : "4",
        fill: kind === "VERIFIED" ? "#22C55E" : kind === "FALSE" ? "#E11D48" : "#B5A092",
        stroke: p.t.id === selectedId ? "#FFFFFF" : "none",
        "stroke-width": "2",
      });
      refs.sparkSvg.appendChild(circle);
    }
    const selected = triggers.find((t) => t.id === selectedId);
    if (selected) {
      refs.sparkTooltipEl.hidden = false;
      refs.sparkTooltipEl.textContent =
        (selected.badge_tag || selected.verdict.replace(/_/g, " ")) + " \u00b7 " + formatClock(selected.trigger_sec);
      refs.sparkTooltipEl.style.left = String(Math.min(92, Math.max(8, (selected.trigger_sec / total) * 100))) + "%";
    } else {
      refs.sparkTooltipEl.hidden = true;
    }
  }

  function renderRing(): void {
    const total = triggers.length;
    const verified = triggers.filter((t) => verdictKindOf(t.verdict) === "VERIFIED").length;
    const pct = total > 0 ? Math.round((verified / total) * 100) : 0;
    refs.ringPctEl.textContent = String(pct) + "%";
    refs.ringFgEl.style.strokeDashoffset = String(RING_C * (1 - pct / 100));
  }

  function platformOfUrl(url: string): string {
    try {
      const host = new URL(url).hostname.toLowerCase();
      if (host.includes("youtube") || host === "youtu.be") return "youtube";
      if (host.includes("instagram")) return "instagram";
      if (host.includes("x.com") || host.includes("twitter")) return "x";
    } catch {
      return "web";
    }
    return "web";
  }

  function onWindowMessage(event: MessageEvent<unknown>): void {
    if (!current) return;
    let data: unknown = event.data;
    if (typeof data === "string") {
      try {
        data = JSON.parse(data) as unknown;
      } catch {
        return;
      }
    }
    if (typeof data !== "object" || data === null) return;
    const record = data as Record<string, unknown>;
    if (record["event"] !== "infoDelivery") return;
    const info = record["info"];
    if (typeof info !== "object" || info === null) return;
    const infoRecord = info as Record<string, unknown>;
    const dur = infoRecord["duration"];
    if (typeof dur === "number" && dur > 0) durationSec = dur;
    const cur = infoRecord["currentTime"];
    if (typeof cur === "number" && triggers.length > 0) {
      let reached: RawTrigger | null = null;
      for (const t of triggers) {
        if (t.trigger_sec <= cur) reached = t;
      }
      if (reached && reached.id !== selectedId) {
        selectedId = reached.id;
        renderDots();
        renderSpark();
      }
    }
  }

  function startPoll(): void {
    stopPoll();
    pollTimer = window.setInterval(() => {
      if (!current || platformOfUrl(current.url) !== "youtube") return;
      const win = refs.iframeEl.contentWindow;
      if (win) {
        win.postMessage(JSON.stringify({ event: "command", func: "getCurrentTime", args: [] }), "https://www.youtube.com");
      }
    }, 700);
  }

  refs.toastCloseBtn.addEventListener("click", () => {
    refs.toastEl.hidden = true;
  });

  return {
    open(scan: StoredScan): void {
      current = scan;
      triggers = scan.triggers.slice();
      selectedId = null;
      durationSec = 0;
      deepfakeLines = [];
      refs.deepfakeBoxEl.hidden = true;
      refs.deepfakeModelsEl.textContent = "";
      refs.toastEl.hidden = true;
      refs.titleEl.textContent = scan.title;
      refs.subEl.textContent = platformLabel(scan.platform) + " \u00b7 " + scan.url;
      refs.stageEl.dataset["aspect"] = scan.aspect;
      const platform = platformOfUrl(scan.url);
      const videoId = youtubeVideoId(scan.url);
      refs.fallbackEl.hidden = true;
      refs.iframeEl.hidden = false;
      if (platform === "youtube" && videoId) {
        refs.iframeEl.src =
          "https://www.youtube.com/embed/" + encodeURIComponent(videoId) +
          "?enablejsapi=1&playsinline=1&rel=0&autoplay=1";
        refs.fallbackEl.hidden = true;
        refs.iframeEl.hidden = false;
      } else if (platform === "instagram") {
        const reelId = instagramReelId(scan.url);
        if (reelId) {
          refs.iframeEl.src = "https://www.instagram.com/reel/" + encodeURIComponent(reelId) + "/embed/captioned/";
        } else {
          refs.iframeEl.src = scan.url;
        }
      } else {
        refs.iframeEl.hidden = true;
        refs.iframeEl.removeAttribute("src");
        refs.fallbackEl.hidden = false;
        refs.fallbackMsgEl.textContent =
          "This platform blocks embedded playback. Checkpoints still stream below \u2014 open the post in your browser to watch.";
        refs.fallbackLinkEl.href = scan.url;
      }
      window.addEventListener("message", onWindowMessage);
      startPoll();
      renderDots();
      renderStepper();
      renderSpark();
      renderRing();
      refs.progressSubEl.textContent = "Streaming checkpoints\u2026";
    },
    close(): void {
      stopPoll();
      window.removeEventListener("message", onWindowMessage);
      refs.iframeEl.hidden = true;
      refs.iframeEl.removeAttribute("src");
      current = null;
      triggers = [];
      selectedId = null;
    },
    addTriggers(incoming: RawTrigger[]): void {
      const byId = new Map<string, RawTrigger>();
      for (const t of triggers) byId.set(t.id, t);
      let added = false;
      for (const t of incoming) {
        if (!byId.has(t.id)) added = true;
        byId.set(t.id, t);
      }
      triggers = Array.from(byId.values()).sort((a, b) => a.trigger_sec - b.trigger_sec);
      renderDots();
      renderStepper();
      renderSpark();
      renderRing();
      if (added && current) {
        refs.progressSubEl.textContent =
          String(triggers.length) + " checkpoint" + (triggers.length === 1 ? "" : "s") + " so far";
      }
    },
    setScanning(scanning: boolean): void {
      if (!scanning) {
        refs.progressSubEl.textContent =
          String(triggers.length) + " checkpoint" + (triggers.length === 1 ? "" : "s") + " \u00b7 tap a dot to jump";
      }
    },
    setProgressNote(text: string): void {
      refs.progressSubEl.textContent = text;
    },
    showDeepfake(summary: DeepfakeSummary): void {
      refs.deepfakeBoxEl.hidden = false;
      const fake = summary.verdict === "DEEPFAKE_DETECTED" || summary.verdict === "SUSPICIOUS_MANIPULATION";
      refs.deepfakeVerdictEl.textContent =
        summary.verdict.replace(/_/g, " ") +
        (summary.score !== null ? " \u00b7 " + String(Math.round(summary.score * 100)) + "%" : "");
      refs.deepfakeVerdictEl.className = fake ? "is-fake" : "is-real";
      refs.deepfakeDetailEl.textContent = summary.summary || "Forensics complete.";
      const parts: string[] = [];
      if (summary.visualScore !== null) parts.push("VISUAL " + String(Math.round(summary.visualScore * 100)) + "%");
      if (summary.faceSwapScore !== null) parts.push("FACE-SWAP " + String(Math.round(summary.faceSwapScore * 100)) + "%");
      if (summary.aiScore !== null) parts.push("AI " + String(Math.round(summary.aiScore * 100)) + "%");
      if (parts.length > 0) {
        refs.deepfakeModelsEl.textContent = parts.join(" \u00b7 ");
      }
    },
    appendDeepfakeLine(line: string): void {
      deepfakeLines.push(line);
      if (deepfakeLines.length > 6) deepfakeLines = deepfakeLines.slice(-6);
      refs.deepfakeBoxEl.hidden = false;
      refs.deepfakeModelsEl.textContent = deepfakeLines.join("\n");
    },
  };
}

export function currentAspectOf(url: string): "horizontal" | "vertical" {
  return detectAspect(url);
}
