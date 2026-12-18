import { buildDial, renderDial } from "../lib/dial";
import { clearChildren, h } from "../lib/dom";
import { countsFromTriggers } from "../lib/store";
import type { StoredScan } from "../lib/types";
import { formatClock } from "../lib/types";
import { platformLabel, platformShort } from "../lib/url";

export interface BreakdownRefs {
  dialSvg: SVGSVGElement;
  dialWrap: HTMLElement;
  dialPctEl: HTMLElement;
  dialLabelEl: HTMLElement;
  titleEl: HTMLElement;
  subEl: HTMLElement;
  platformBadgeEl: HTMLElement;
  platformNameEl: HTMLElement;
  platformSubEl: HTMLElement;
  rowsEl: HTMLElement;
  historyEl: HTMLElement;
  menuEl: HTMLElement;
}

export interface BreakdownCallbacks {
  onOpenScan: (scan: StoredScan) => void;
  onRescan: () => void;
  onDeepfake: () => void;
  onClearHistory: () => void;
}

function historyRow(scan: StoredScan, callbacks: BreakdownCallbacks): HTMLButtonElement {
  const badge = h("span", { class: "history-badge", text: platformShort(scan.platform) });
  const main = h("span", { class: "history-main" });
  const title = h("span", { class: "history-title", text: scan.title });
  const when = new Date(scan.checkedAt);
  const stamp =
    (Number.isFinite(when.getTime()) ? when.toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "") +
    " · " + platformLabel(scan.platform);
  const sub = h("span", { class: "history-sub", text: stamp });
  main.appendChild(title);
  main.appendChild(sub);
  const verdictText =
    scan.scorePct !== null
      ? scan.flaggedCount > 0
        ? "FAKE " + String(100 - scan.scorePct) + "%"
        : "REAL " + String(scan.scorePct) + "%"
      : scan.verdictLabel || "SCANNED";
  const verdict = h("span", {
    class: "history-verdict " + (scan.flaggedCount > 0 ? "is-flagged" : "is-verified"),
    text: verdictText,
  });
  const row = h("button", { class: "history-row", type: "button" }, [badge, main, verdict]);
  row.addEventListener("click", () => callbacks.onOpenScan(scan));
  return row;
}

function breakdownRow(
  label: string,
  dotClass: string,
  count: number,
  total: number,
): HTMLDivElement {
  const pct = total > 0 ? Math.round((count / total) * 100) : 0;
  return h("div", { class: "breakdown-row" }, [
    h("span", { class: "row-dot " + dotClass }),
    h("span", { class: "row-label", text: label }),
    h("span", { class: "row-frac", text: String(count) + "/" + String(total) }),
    h("span", { class: "row-pct", text: String(pct) + "%" }),
    h("span", { class: "row-dots", text: "..." }),
  ]);
}

export function initBreakdownDial(refs: BreakdownRefs): void {
  buildDial(refs.dialSvg);
}

export function renderBreakdownScan(
  refs: BreakdownRefs,
  scan: StoredScan,
  scanning: boolean,
): void {
  refs.titleEl.textContent = "Truth Score";
  refs.subEl.textContent = scanning ? "Streaming checkpoints as they arrive" : "Latest completed scan";
  refs.platformBadgeEl.textContent = platformShort(scan.platform);
  refs.platformNameEl.textContent = platformLabel(scan.platform);
  refs.platformSubEl.textContent = scan.title;
  const counts = countsFromTriggers(scan.triggers);
  renderDial(refs.dialSvg, {
    verified: counts.verified,
    misleading: counts.misleading,
    flagged: counts.flagged,
  });
  refs.dialWrap.classList.toggle("is-scanning", scanning);
  if (scanning) {
    refs.dialPctEl.textContent = "...";
    refs.dialLabelEl.textContent = "Scanning...";
  } else if (counts.scorePct !== null) {
    refs.dialPctEl.textContent = String(counts.scorePct) + "%";
    refs.dialLabelEl.textContent =
      counts.scorePct >= 80 ? "Authentic" : counts.scorePct >= 50 ? "Mixed" : "Flagged";
  } else {
    refs.dialPctEl.textContent = "--%";
    refs.dialLabelEl.textContent = "No claims";
  }
  refs.rowsEl.hidden = false;
  refs.historyEl.hidden = true;
  clearChildren(refs.rowsEl);
  refs.rowsEl.appendChild(breakdownRow("Verified", "is-verified", counts.verified, counts.total));
  refs.rowsEl.appendChild(breakdownRow("Misleading", "is-misleading", counts.misleading, counts.total));
  refs.rowsEl.appendChild(breakdownRow("False / Fake", "is-false", counts.flagged, counts.total));
}

export function renderBreakdownHistory(
  refs: BreakdownRefs,
  items: StoredScan[],
  callbacks: BreakdownCallbacks,
): void {
  refs.titleEl.textContent = "Scan History";
  refs.subEl.textContent = String(items.length) + " videos checked";
  const latest = items[0] ?? null;
  refs.platformBadgeEl.textContent = latest ? platformShort(latest.platform) : "?";
  refs.platformNameEl.textContent = latest ? platformLabel(latest.platform) : "Local";
  refs.platformSubEl.textContent = latest ? latest.title : "On-device history";
  const counts = latest ? countsFromTriggers(latest.triggers) : { verified: 0, misleading: 0, flagged: 0, scorePct: null };
  renderDial(refs.dialSvg, {
    verified: counts.verified,
    misleading: counts.misleading,
    flagged: counts.flagged,
  });
  refs.dialWrap.classList.remove("is-scanning");
  refs.dialPctEl.textContent = counts.scorePct !== null ? String(counts.scorePct) + "%" : "--%";
  refs.dialLabelEl.textContent = latest ? latest.verdictLabel || "Latest" : "Empty";
  refs.rowsEl.hidden = true;
  refs.historyEl.hidden = false;
  clearChildren(refs.historyEl);
  if (items.length === 0) {
    refs.historyEl.appendChild(h("p", { class: "history-empty", text: "No scans yet. Paste a link on Home to verify your first video." }));
    return;
  }
  for (const scan of items) {
    refs.historyEl.appendChild(historyRow(scan, callbacks));
  }
  void formatClock;
}
