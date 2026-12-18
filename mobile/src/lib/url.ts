import type { Aspect, PlatformId } from "./types";

/** First http(s) URL found in messy share text, or null. Mirrors the Rust
 *  extractor in src-tauri/src/lib.rs (covered by cargo unit tests). */
export function extractFirstUrl(text: string | null | undefined): string | null {
  if (!text) return null;
  const httpIdx = text.indexOf("http://");
  const httpsIdx = text.indexOf("https://");
  let start = -1;
  if (httpIdx !== -1 && httpsIdx !== -1) start = Math.min(httpIdx, httpsIdx);
  else start = httpIdx !== -1 ? httpIdx : httpsIdx;
  if (start === -1) return null;
  let end = text.length;
  for (let i = start; i < text.length; i += 1) {
    const ch = text.charAt(i);
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || ch === '"' || ch === "'" || ch === "<" || ch === ">") {
      end = i;
      break;
    }
  }
  const url = text.slice(start, end).trim();
  return url.length > 8 ? url : null;
}

export function platformOf(url: string): PlatformId {
  let host = "";
  try {
    host = new URL(url).hostname.toLowerCase();
  } catch {
    return "web";
  }
  if (host.includes("youtube") || host === "youtu.be") return "youtube";
  if (host.includes("instagram")) return "instagram";
  if (host === "x.com" || host.endsWith(".x.com") || host.includes("twitter")) return "x";
  return "web";
}

export function youtubeVideoId(url: string): string | null {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();
    if (host === "youtu.be") {
      const id = parsed.pathname.split("/").filter(Boolean)[0] ?? "";
      return id.length >= 6 ? id : null;
    }
    if (host.includes("youtube")) {
      const v = parsed.searchParams.get("v");
      if (v && v.length >= 6) return v;
      const parts = parsed.pathname.split("/").filter(Boolean);
      const markerIdx = parts.findIndex((p) => p === "shorts" || p === "embed" || p === "live");
      if (markerIdx !== -1) {
        const id = parts[markerIdx + 1] ?? "";
        return id.length >= 6 ? id : null;
      }
    }
  } catch {
    return null;
  }
  return null;
}

export function instagramReelId(url: string): string | null {
  try {
    const parts = new URL(url).pathname.split("/").filter(Boolean);
    const markerIdx = parts.findIndex((p) => p === "reel" || p === "reels" || p === "p");
    if (markerIdx !== -1) {
      const id = parts[markerIdx + 1] ?? "";
      return id.length >= 4 ? id : null;
    }
  } catch {
    return null;
  }
  return null;
}

/** Mirrors Rust detect_aspect: watch/youtu.be -> horizontal 16:9;
 *  Shorts/Reels/X -> vertical 9:16. */
export function detectAspect(url: string): Aspect {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return "horizontal";
  }
  const host = parsed.hostname.toLowerCase();
  const path = parsed.pathname.toLowerCase();
  if (path.includes("/shorts/")) return "vertical";
  if (host.includes("instagram")) return "vertical";
  if (host === "x.com" || host.endsWith(".x.com") || host.includes("twitter")) return "vertical";
  return "horizontal";
}

export function youtubeThumbUrl(videoId: string | null): string | null {
  return videoId ? "https://i.ytimg.com/vi/" + encodeURIComponent(videoId) + "/hqdefault.jpg" : null;
}

export function platformLabel(platform: PlatformId): string {
  if (platform === "youtube") return "YouTube";
  if (platform === "instagram") return "Instagram";
  if (platform === "x") return "X / Twitter";
  return "Web";
}

export function platformShort(platform: PlatformId): string {
  if (platform === "youtube") return "YT";
  if (platform === "instagram") return "IG";
  if (platform === "x") return "X";
  return "W";
}
