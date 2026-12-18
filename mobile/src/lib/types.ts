export interface BackendSettings {
  backendUrl: string;
  apiKey: string;
}

export interface BackendHealth {
  status: string;
  deepfakeStatus: string | null;
  llmConfigured: boolean | null;
}

export type PlatformId = "youtube" | "instagram" | "x" | "web";
export type Aspect = "horizontal" | "vertical";
export type VerdictKind = "VERIFIED" | "MISLEADING" | "OUT_OF_CONTEXT" | "FALSE" | "UNKNOWN";

export interface RawTrigger {
  id: string;
  trigger_sec: number;
  verdict: string;
  badge_tag?: string;
  headline?: string;
  claim?: string;
  explanation?: string;
  sources?: Array<{ title?: string; url?: string }>;
  kind?: string;
}

export interface StoredScan {
  id: string;
  url: string;
  title: string;
  platform: PlatformId;
  videoId: string | null;
  aspect: Aspect;
  checkedAt: number;
  verifiedCount: number;
  flaggedCount: number;
  misleadingCount: number;
  totalCount: number;
  scorePct: number | null;
  verdictLabel: string;
  triggers: RawTrigger[];
}

export type FactStreamEvent =
  | { type: "step"; stepId: string; status: string; message: string }
  | { type: "part"; triggers: RawTrigger[] }
  | { type: "part_ready"; triggers: RawTrigger[] }
  | { type: "done"; totalTriggers: number }
  | { type: "result"; payload: unknown }
  | { type: "error"; detail: string }
  | { type: "other"; raw: Record<string, unknown> };

export interface DeepfakeSummary {
  verdict: string;
  score: number | null;
  faceSwapScore: number | null;
  aiScore: number | null;
  visualScore: number | null;
  summary: string;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function asString(value: unknown): string {
  return typeof value === "string" ? value : "";
}

export function asNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function parseTrigger(raw: unknown): RawTrigger | null {
  if (!isRecord(raw)) return null;
  const id = asString(raw["id"]);
  const sec = asNumber(raw["trigger_sec"]);
  if (!id || sec === null) return null;
  const trigger: RawTrigger = {
    id,
    trigger_sec: sec,
    verdict: asString(raw["verdict"]).toUpperCase() || "UNKNOWN",
  };
  const badge = asString(raw["badge_tag"]);
  if (badge) trigger.badge_tag = badge;
  const headline = asString(raw["headline"]);
  if (headline) trigger.headline = headline;
  const claim = asString(raw["claim"]);
  if (claim) trigger.claim = claim;
  const explanation = asString(raw["explanation"]);
  if (explanation) trigger.explanation = explanation;
  const kind = asString(raw["kind"]);
  if (kind) trigger.kind = kind;
  const sourcesRaw = raw["sources"];
  if (Array.isArray(sourcesRaw)) {
    const sources: Array<{ title?: string; url?: string }> = [];
    for (const item of sourcesRaw) {
      if (!isRecord(item)) continue;
      const entry: { title?: string; url?: string } = {};
      const t = asString(item["title"]);
      const u = asString(item["url"]);
      if (t) entry.title = t;
      if (u) entry.url = u;
      if (entry.title || entry.url) sources.push(entry);
    }
    if (sources.length > 0) trigger.sources = sources;
  }
  return trigger;
}

export function parseFactEvent(raw: unknown): FactStreamEvent {
  if (!isRecord(raw)) return { type: "other", raw: {} };
  const type = asString(raw["type"]);
  if (type === "step") {
    return {
      type: "step",
      stepId: asString(raw["step_id"]),
      status: asString(raw["status"]),
      message: asString(raw["message"]),
    };
  }
  if (type === "part_ready" || type === "part") {
    const list = raw["triggers"];
    const triggers: RawTrigger[] = [];
    if (Array.isArray(list)) {
      for (const item of list) {
        const parsed = parseTrigger(item);
        if (parsed) triggers.push(parsed);
      }
    }
    return type === "part_ready" ? { type: "part_ready", triggers } : { type: "part", triggers };
  }
  if (type === "done") {
    return { type: "done", totalTriggers: asNumber(raw["total_triggers"]) ?? 0 };
  }
  if (type === "result") {
    return { type: "result", payload: raw["payload"] ?? null };
  }
  if (type === "error") {
    return { type: "error", detail: asString(raw["detail"]) || "Stream error" };
  }
  return { type: "other", raw };
}

export function verdictKindOf(verdict: string): VerdictKind {
  const v = verdict.toUpperCase();
  if (v === "VERIFIED" || v === "AUTHENTIC") return "VERIFIED";
  if (v === "MISLEADING") return "MISLEADING";
  if (v === "OUT_OF_CONTEXT") return "OUT_OF_CONTEXT";
  if (v === "FALSE" || v === "DEEPFAKE_DETECTED" || v === "SUSPICIOUS_MANIPULATION") return "FALSE";
  return "UNKNOWN";
}

export function formatClock(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m + ":" + String(s).padStart(2, "0");
}
