import { clearChildren, h } from "../lib/dom";
import type { StoredScan } from "../lib/types";
import { platformLabel, platformShort, youtubeThumbUrl } from "../lib/url";

export interface HomeRefs {
  dateEl: HTMLElement;
  statusEl: HTMLElement;
  countSubEl: HTMLElement;
  spotImg: HTMLImageElement;
  spotForm: HTMLFormElement;
  spotInput: HTMLInputElement;
  latestTitleEl: HTMLElement;
  verifiedCountEl: HTMLElement;
  verifiedPctEl: HTMLElement;
  flaggedCountEl: HTMLElement;
  flaggedPctEl: HTMLElement;
  tiltClusterEl: HTMLElement;
  carouselTrackEl: HTMLElement;
}

export interface HomeView {
  dateLabel: string;
  healthLabel: string;
  healthOk: boolean;
  history: StoredScan[];
  latest: StoredScan | null;
  activeFilter: string | null;
}

export interface HomeCallbacks {
  onOpenScan: (scan: StoredScan) => void;
  onSubmitUrl: (raw: string) => void;
  onViewHistory: () => void;
  onFilterChange: (filter: string | null) => void;
}

const FILTERS: Array<{ label: string; tilt: string }> = [
  { label: "YouTube", tilt: "-4" },
  { label: "Instagram Reels", tilt: "5" },
  { label: "X / Twitter", tilt: "-2" },
  { label: "No Cap", tilt: "5" },
  { label: "Deepfake", tilt: "-4" },
  { label: "Misleading", tilt: "-2" },
];

function matchesFilter(scan: StoredScan, filter: string | null): boolean {
  if (!filter) return true;
  if (filter === "YouTube") return scan.platform === "youtube";
  if (filter === "Instagram Reels") return scan.platform === "instagram";
  if (filter === "X / Twitter") return scan.platform === "x";
  if (filter === "No Cap") return scan.totalCount > 0 && scan.flaggedCount === 0;
  if (filter === "Deepfake") return scan.triggers.some((t) => t.kind === "deepfake");
  if (filter === "Misleading") {
    return scan.triggers.some((t) => t.verdict === "MISLEADING" || t.verdict === "OUT_OF_CONTEXT");
  }
  return true;
}

export function renderHome(refs: HomeRefs, view: HomeView, callbacks: HomeCallbacks): void {
  refs.dateEl.textContent = view.dateLabel;
  refs.statusEl.textContent = view.healthLabel;
  refs.statusEl.classList.toggle("is-ok", view.healthOk);
  refs.countSubEl.textContent = String(view.history.length) + " videos checked";

  const latestThumb = view.latest ? youtubeThumbUrl(view.latest.videoId) : null;
  if (latestThumb) {
    refs.spotImg.src = latestThumb;
    refs.spotImg.classList.remove("is-icon");
    refs.spotImg.hidden = false;
  } else {
    refs.spotImg.src = "media/icon.svg";
    refs.spotImg.classList.add("is-icon");
    refs.spotImg.hidden = false;
  }

  refs.latestTitleEl.textContent = view.latest ? view.latest.title : "Quick Check";
  const verified = view.latest ? view.latest.verifiedCount : 0;
  const flagged = view.latest ? view.latest.flaggedCount : 0;
  const total = view.latest ? view.latest.totalCount : 0;
  refs.verifiedCountEl.textContent = String(verified);
  refs.flaggedCountEl.textContent = String(flagged);
  refs.verifiedPctEl.textContent =
    "Verified" + (total > 0 ? " · " + String(Math.round((verified / total) * 100)) + "%" : "");
  refs.flaggedPctEl.textContent =
    "Flagged" + (total > 0 ? " · " + String(Math.round((flagged / total) * 100)) + "%" : "");

  clearChildren(refs.tiltClusterEl);
  for (const filter of FILTERS) {
    const btn = h("button", {
      class: "tilt-pill" + (view.activeFilter === filter.label ? " is-active" : ""),
      text: filter.label,
      type: "button",
      dataset: { tilt: filter.tilt },
    });
    btn.addEventListener("click", () => {
      callbacks.onFilterChange(view.activeFilter === filter.label ? null : filter.label);
    });
    refs.tiltClusterEl.appendChild(btn);
  }

  clearChildren(refs.carouselTrackEl);
  const visible = view.history.filter((scan) => matchesFilter(scan, view.activeFilter));
  if (visible.length === 0) {
    const empty = h("span", { text: view.history.length === 0 ? "No scans yet" : "No matches", class: "history-empty" });
    refs.carouselTrackEl.appendChild(empty);
    return;
  }
  for (const scan of visible.slice(0, 8)) {
    const btn = h("button", {
      class: "thumb-btn" + (view.latest && scan.url === view.latest.url ? " is-active" : ""),
      type: "button",
      ariaLabel: scan.title,
      title: scan.title,
    });
    const thumb = youtubeThumbUrl(scan.videoId);
    if (thumb) {
      const img = h("img", { src: thumb, alt: "" });
      img.addEventListener("error", () => {
        clearChildren(btn);
        btn.textContent = platformShort(scan.platform);
      });
      btn.appendChild(img);
    } else {
      btn.textContent = platformShort(scan.platform);
    }
    btn.addEventListener("click", () => callbacks.onOpenScan(scan));
    refs.carouselTrackEl.appendChild(btn);
  }
  void platformLabel;
}
