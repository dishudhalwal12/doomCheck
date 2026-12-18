use std::sync::Mutex;
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tauri::ipc::Channel;
use tauri::State;

/// Pending share-intent URL captured before the WebView finished mounting
/// (Android ACTION_SEND / iOS deep link). Taken exactly once by the UI.
#[derive(Default)]
struct PendingSharedUrl(Mutex<Option<String>>);

/// First http(s) URL in messy share text (e.g. "Title https://youtu.be/…"),
/// mirroring the TypeScript extractor in src/lib/url.ts.
fn extract_first_url(text: &str) -> Option<String> {
    let http = text.find("http://");
    let https = text.find("https://");
    let start = match (http, https) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    let rest = &text[start..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '"' || c == '\'' || c == '<' || c == '>')
        .unwrap_or(rest.len());
    let url = rest[..end].trim();
    if url.len() > 8 {
        Some(url.to_string())
    } else {
        None
    }
}

fn normalize_pending(text: &str) -> Option<String> {
    extract_first_url(text)
}

/// Responsive aspect: YouTube watch/youtu.be -> horizontal 16:9;
/// Shorts / Reels / X -> vertical 9:16.
fn detect_aspect(url: &str) -> &'static str {
    let lower = url.to_lowercase();
    if lower.contains("/shorts/") {
        return "vertical";
    }
    if lower.contains("instagram.com") {
        return "vertical";
    }
    if lower.contains("x.com") || lower.contains("twitter.com") {
        return "vertical";
    }
    "horizontal"
}

#[tauri::command]
fn detect_aspect_command(url: String) -> &'static str {
    detect_aspect(&url)
}

#[derive(Debug, Deserialize, Serialize)]
struct HealthInfo {
    status: String,
    #[serde(default)]
    deepfake_status: Option<String>,
    #[serde(default)]
    llm_configured: Option<bool>,
}

fn trimmed_base(backend_url: &str) -> String {
    backend_url.trim().trim_end_matches('/').to_string()
}

#[tauri::command]
async fn check_backend_health(backend_url: String) -> Result<HealthInfo, String> {
    let base = trimmed_base(&backend_url);
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(3))
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(format!("{base}/health"))
        .send()
        .await
        .map_err(|e| format!("backend unreachable: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("backend health HTTP {}", resp.status()));
    }
    resp.json::<HealthInfo>()
        .await
        .map_err(|e| format!("invalid health response: {e}"))
}

async fn stream_ndjson(
    endpoint_path: &str,
    backend_url: &str,
    api_key: Option<String>,
    payload: serde_json::Value,
    on_event: Channel<String>,
) -> Result<(), String> {
    let base = trimmed_base(backend_url);
    if base.is_empty() {
        return Err("backend URL is empty".to_string());
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| e.to_string())?;
    let mut req = client
        .post(format!("{base}{endpoint_path}"))
        .header("Content-Type", "application/json")
        .json(&payload);
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        req = req.header("X-API-Key", key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("backend unreachable: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let detail = resp.text().await.unwrap_or_default();
        let short: String = detail.chars().take(240).collect();
        return Err(format!("backend HTTP {status}: {short}"));
    }
    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("stream interrupted: {e}"))?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(idx) = buffer.find('\n') {
            let line: String = buffer.drain(..=idx).collect();
            let line = line.trim();
            if !line.is_empty() {
                on_event
                    .send(line.to_string())
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    let tail = buffer.trim();
    if !tail.is_empty() {
        on_event
            .send(tail.to_string())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
async fn start_factcheck_stream(
    backend_url: String,
    api_key: Option<String>,
    video_url: String,
    on_event: Channel<String>,
) -> Result<(), String> {
    let payload = serde_json::json!({ "url": video_url });
    stream_ndjson("/analyze/stream", &backend_url, api_key, payload, on_event).await
}

#[tauri::command]
async fn start_deepfake_stream(
    backend_url: String,
    api_key: Option<String>,
    video_url: String,
    start_sec: Option<f64>,
    end_sec: Option<f64>,
    on_event: Channel<String>,
) -> Result<(), String> {
    let mut payload = serde_json::json!({
        "url": video_url,
        "capture_source": "mobile",
    });
    if let (Some(start), Some(end)) = (start_sec, end_sec) {
        payload["start_sec"] = serde_json::json!(start);
        payload["end_sec"] = serde_json::json!(end);
    }
    stream_ndjson(
        "/analyze-deepfake/stream",
        &backend_url,
        api_key,
        payload,
        on_event,
    )
    .await
}

#[tauri::command]
fn get_pending_shared_url(state: State<'_, PendingSharedUrl>) -> Option<String> {
    match state.0.lock() {
        Ok(mut guard) => guard.take(),
        Err(_) => None,
    }
}

#[tauri::command]
fn set_pending_shared_url(state: State<'_, PendingSharedUrl>, url: String) {
    if let Some(clean) = normalize_pending(&url) {
        if let Ok(mut guard) = state.0.lock() {
            *guard = Some(clean);
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[allow(unused_mut)]
    let mut builder = tauri::Builder::default();
    #[cfg(mobile)]
    {
        builder = builder.plugin(tauri_plugin_deep_link::init());
    }
    builder
        .manage(PendingSharedUrl::default())
        .setup(|app| {
            if cfg!(debug_assertions) {
                app.handle().plugin(
                    tauri_plugin_log::Builder::default()
                        .level(log::LevelFilter::Info)
                        .build(),
                )?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_backend_health,
            start_factcheck_stream,
            start_deepfake_stream,
            get_pending_shared_url,
            set_pending_shared_url,
            detect_aspect_command
        ])
        .run(tauri::generate_context!())
        .expect("error while building tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_url_from_messy_youtube_share() {
        let text = "FDR Never Prosecuted https://youtu.be/dkxGq3V2bnU?si=abc123 please check";
        assert_eq!(
            extract_first_url(text).as_deref(),
            Some("https://youtu.be/dkxGq3V2bnU?si=abc123")
        );
    }

    #[test]
    fn extracts_url_from_instagram_and_x_shares() {
        assert_eq!(
            extract_first_url("Watch this https://www.instagram.com/reel/CxYzAbC/?utm_source=ig_web").as_deref(),
            Some("https://www.instagram.com/reel/CxYzAbC/?utm_source=ig_web")
        );
        assert_eq!(
            extract_first_url("\"check this http://x.com/user/status/1234567890\"").as_deref(),
            Some("http://x.com/user/status/1234567890")
        );
    }

    #[test]
    fn no_url_returns_none() {
        assert_eq!(extract_first_url("no links here"), None);
        assert_eq!(extract_first_url(""), None);
        assert_eq!(extract_first_url("see http://x"), None);
    }

    #[test]
    fn normalize_pending_rejects_garbage() {
        assert_eq!(normalize_pending("hello"), None);
        assert_eq!(
            normalize_pending("share: https://www.youtube.com/watch?v=abc12345678"),
            Some("https://www.youtube.com/watch?v=abc12345678".to_string())
        );
    }

    #[test]
    fn aspect_watch_is_horizontal() {
        assert_eq!(detect_aspect("https://www.youtube.com/watch?v=dQw4w9WgXcQ"), "horizontal");
        assert_eq!(detect_aspect("https://youtu.be/dQw4w9WgXcQ"), "horizontal");
    }

    #[test]
    fn aspect_shorts_reels_x_are_vertical() {
        assert_eq!(detect_aspect("https://www.youtube.com/shorts/dQw4w9WgXcQ"), "vertical");
        assert_eq!(detect_aspect("https://www.instagram.com/reel/CxYzAbC/"), "vertical");
        assert_eq!(detect_aspect("https://www.instagram.com/reels/CxYzAbC/"), "vertical");
        assert_eq!(detect_aspect("https://x.com/user/status/1234567890"), "vertical");
        assert_eq!(detect_aspect("https://twitter.com/user/status/1234567890"), "vertical");
    }
}
