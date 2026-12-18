import { Channel, invoke } from "@tauri-apps/api/core";
import type {
  BackendHealth,
  BackendSettings,
  DeepfakeSummary,
  FactStreamEvent,
} from "./types";
import { asNumber, asString, isRecord, parseFactEvent } from "./types";

const SETTINGS_KEY = "doomcheck.backendSettings";
export const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

export function loadSettings(): BackendSettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_KEY);
    if (raw) {
      const parsed: unknown = JSON.parse(raw);
      if (isRecord(parsed)) {
        return {
          backendUrl: asString(parsed["backendUrl"]).replace(/\/+$/, "") || DEFAULT_BACKEND_URL,
          apiKey: asString(parsed["apiKey"]),
        };
      }
    }
  } catch {
    /* corrupted settings fall back to defaults */
  }
  return { backendUrl: DEFAULT_BACKEND_URL, apiKey: "" };
}

export function saveSettings(settings: BackendSettings): void {
  try {
    window.localStorage.setItem(
      SETTINGS_KEY,
      JSON.stringify({
        backendUrl: settings.backendUrl.replace(/\/+$/, ""),
        apiKey: settings.apiKey,
      }),
    );
  } catch {
    /* storage unavailable: settings stay in-memory only */
  }
}

export async function checkHealth(settings: BackendSettings): Promise<BackendHealth | null> {
  try {
    const raw: unknown = await invoke("check_backend_health", {
      backendUrl: settings.backendUrl,
    });
    if (!isRecord(raw)) return null;
    const deepfake = asString(raw["deepfake_status"]);
    const llm = raw["llm_configured"];
    return {
      status: asString(raw["status"]) || "unknown",
      deepfakeStatus: deepfake || null,
      llmConfigured: typeof llm === "boolean" ? llm : null,
    };
  } catch {
    return null;
  }
}

export async function getPendingSharedUrl(): Promise<string | null> {
  try {
    const raw: unknown = await invoke("get_pending_shared_url");
    return typeof raw === "string" && raw.length > 0 ? raw : null;
  } catch {
    return null;
  }
}

export async function setPendingSharedUrl(url: string): Promise<void> {
  try {
    await invoke("set_pending_shared_url", { url });
  } catch {
    /* Rust store is an optimization; the JS bridge value still applies */
  }
}

export interface StreamHandlers {
  onEvent: (event: FactStreamEvent) => void;
  onError?: (message: string) => void;
}

export async function startFactcheckStream(
  settings: BackendSettings,
  videoUrl: string,
  handlers: StreamHandlers,
): Promise<void> {
  const channel = new Channel<unknown>();
  channel.onmessage = (raw: unknown) => {
    handlers.onEvent(parseFactEvent(raw));
  };
  try {
    await invoke("start_factcheck_stream", {
      backendUrl: settings.backendUrl,
      apiKey: settings.apiKey ? settings.apiKey : null,
      videoUrl,
      onEvent: channel,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (handlers.onError) handlers.onError(message);
    else handlers.onEvent({ type: "error", detail: message });
  }
}

export async function startDeepfakeStream(
  settings: BackendSettings,
  videoUrl: string,
  handlers: StreamHandlers,
): Promise<void> {
  const channel = new Channel<unknown>();
  channel.onmessage = (raw: unknown) => {
    handlers.onEvent(parseFactEvent(raw));
  };
  try {
    await invoke("start_deepfake_stream", {
      backendUrl: settings.backendUrl,
      apiKey: settings.apiKey ? settings.apiKey : null,
      videoUrl,
      startSec: null,
      endSec: null,
      onEvent: channel,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (handlers.onError) handlers.onError(message);
    else handlers.onEvent({ type: "error", detail: message });
  }
}

export function parseDeepfakeSummary(payload: unknown): DeepfakeSummary {
  const empty: DeepfakeSummary = {
    verdict: "UNKNOWN",
    score: null,
    faceSwapScore: null,
    aiScore: null,
    visualScore: null,
    summary: "",
  };
  if (!isRecord(payload)) return empty;
  const analysisRaw = payload["deepfake_analysis"];
  const analysis = isRecord(analysisRaw) ? analysisRaw : payload;
  const verdict = asString(analysis["verdict"]).toUpperCase() || "UNKNOWN";
  const summaryRaw = asString(analysis["plain_reason"]) || asString(analysis["reason"]);
  return {
    verdict,
    score: asNumber(analysis["deepfake_score"]),
    faceSwapScore: asNumber(analysis["face_swap_score"]),
    aiScore: asNumber(analysis["ai_generated_score"]),
    visualScore: asNumber(analysis["visual_vit_prob"]),
    summary: summaryRaw,
  };
}
