import type { StoredScan } from "./types";
import { isRecord, parseTrigger } from "./types";

const HISTORY_KEY = "doomcheck.history.v1";
const MAX_HISTORY = 24;

export function loadHistory(): StoredScan[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const items: StoredScan[] = [];
    for (const entry of parsed) {
      if (!isRecord(entry)) continue;
      const url = typeof entry["url"] === "string" ? entry["url"] : "";
      if (!url) continue;
      const triggersRaw = entry["triggers"];
      const triggers = Array.isArray(triggersRaw)
        ? triggersRaw.map(parseTrigger).filter((t) => t !== null)
        : [];
      const num = (key: string): number => {
        const v = entry[key];
        return typeof v === "number" && Number.isFinite(v) ? v : 0;
      };
      const platformRaw = entry["platform"];
      const platform =
        platformRaw === "youtube" || platformRaw === "instagram" || platformRaw === "x"
          ? platformRaw
          : "web";
      items.push({
        id: typeof entry["id"] === "string" ? entry["id"] : url,
        url,
        title: typeof entry["title"] === "string" && entry["title"] ? entry["title"] : url,
        platform,
        videoId: typeof entry["videoId"] === "string" ? entry["videoId"] : null,
        aspect: entry["aspect"] === "vertical" ? "vertical" : "horizontal",
        checkedAt: num("checkedAt"),
        verifiedCount: num("verifiedCount"),
        flaggedCount: num("flaggedCount"),
        misleadingCount: num("misleadingCount"),
        totalCount: num("totalCount"),
        scorePct: typeof entry["scorePct"] === "number" ? entry["scorePct"] : null,
        verdictLabel: typeof entry["verdictLabel"] === "string" ? entry["verdictLabel"] : "",
        triggers,
      });
    }
    return items;
  } catch {
    return [];
  }
}

export function saveHistory(items: StoredScan[]): void {
  try {
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY)));
  } catch {
    /* storage full/unavailable: history stays in-memory only */
  }
}

export function upsertScan(items: StoredScan[], scan: StoredScan): StoredScan[] {
  const rest = items.filter((item) => item.url !== scan.url);
  return [scan, ...rest].slice(0, MAX_HISTORY);
}

export function countsFromTriggers(
  triggers: Array<{ verdict: string }>,
): { verified: number; flagged: number; misleading: number; total: number; scorePct: number | null } {
  let verified = 0;
  let flagged = 0;
  let misleading = 0;
  for (const t of triggers) {
    const v = t.verdict.toUpperCase();
    if (v === "VERIFIED" || v === "AUTHENTIC") verified += 1;
    else if (v === "MISLEADING" || v === "OUT_OF_CONTEXT") misleading += 1;
    else if (v) flagged += 1;
  }
  const total = verified + flagged + misleading;
  return {
    verified,
    flagged,
    misleading,
    total,
    scorePct: total > 0 ? Math.round((verified / total) * 100) : null,
  };
}
