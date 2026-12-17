# DoomFilter / DoomCheck

*Built for GDG on Campus NSEC Doomsnight 2026 · Tier 3: Doom's Protocol*

[![CI](https://img.shields.io/github/actions/workflow/status/dishudhalwal12/doomCheck/ci.yml?branch=main&label=CI)](https://github.com/dishudhalwal12/doomCheck/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/dishudhalwal12/doomCheck?label=Latest%20Release)](https://github.com/dishudhalwal12/doomCheck/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Manifest V3](https://img.shields.io/badge/Manifest-V3-E11D48)](https://developer.chrome.com/docs/extensions/develop/concepts/architecture-overview)
[![GHCR Package](https://img.shields.io/badge/GHCR-doomcheck--backend-E11D48?logo=docker&logoColor=white)](https://github.com/dishudhalwal12/doomCheck/pkgs/container/doomcheck-backend)

Instant timestamped fact-checking for YouTube, X/Twitter, and Instagram videos. DoomFilter pulls the transcript, finds check-worthy claims, verifies them against live web results, and pauses the video at each checkpoint with a frosted-glass verdict card and voice readout.

## Direct Download (Fastest Way to Try)

**Extension — from the [latest release](https://github.com/dishudhalwal12/doomCheck/releases/latest):**

- **Chrome / Brave / Edge:** download `doomfilter-chrome-*.zip`, unzip it, then: (1) open `chrome://extensions`, (2) enable **Developer mode**, (3) click **Load unpacked**, and select the unzipped folder.
- **Firefox:** download `doomfilter-firefox-*.xpi`, unzip it, then: (1) open `about:debugging#/runtime/this-firefox`, (2) click **Load Temporary Add-on…**, (3) pick `manifest.json` inside the unzipped folder.

**Backend — one command (Docker, recommended):**

Prerequisite: [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running (Windows: WSL 2 backend; any recent version with Compose v2).

```bash
git pull

docker compose up --build -d
```

That single command builds and starts everything. The image bakes in every local model at a pinned revision — the Wvolf + prithivMLmods ViT classifiers, SigLIP2 secondary, Ateeqq AI-image detector, MelodyMachine audio detector, the Xicor9 EfficientNet-B0 FF++ weights, raiw source classifier, MediaPipe FaceLandmarker, and faster-whisper `base` (see `backend/scripts/prefetch_models.py` and `MODEL_REVISIONS` in `deepfake_service.py`) — so the container runs fully offline with the exact same weights and scoring flow as a local ML install. The first build downloads several GB of dependencies + models and takes a while; later starts reuse the cache and are fast. Verify with `curl http://127.0.0.1:8000/health`.

- **Optional LLM key** (fact-checking only; deepfake detection needs none): copy `backend/.env.example` to `backend/.env`, set `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`, then `docker compose up -d` again to pick it up. Never commit `backend/.env` — it is git-ignored and stays on your machine.
- **One-click wrappers** do the same thing (create `backend/.env` from the example if missing, build, start, wait for `/health`): Windows `powershell -ExecutionPolicy Bypass -File .\run.ps1`, macOS/Linux `./run.sh`.
- **Manage it:** `docker compose logs -f backend` (logs), `docker compose down` (stop), `docker compose up --build -d` (rebuild after pulling new code).
- **Troubleshooting:** “Docker daemon not running” → start Docker Desktop and wait for the engine; port `8000` already in use → stop the other process or `docker compose down` first; a failed first build → check your network connection while it downloads models, then re-run the same command (completed layers are cached).

Published-image alternative (release builds only; may lag the current branch):

```bash
docker run -p 127.0.0.1:8000:8000 --env-file backend/.env ghcr.io/dishudhalwal12/doomcheck-backend:latest
```

## What it does

- FastAPI backend on `http://127.0.0.1:8000`. There is no scan cache: every scan runs 100% live (transcript -> claims -> live search -> verdicts), with Part 1 arming first and Parts 2-N running concurrently.
- Layered timestamped transcripts for YouTube: `youtube-transcript-api` en/hi captions → any-language caption tracks → signed `timedtext` (Innertube/player tracks, JSON3 or SRV3) → extension-supplied timedtext/live-caption fallback → `yt-dlp` + `faster-whisper` (`base`, `int8`, VAD). X/Twitter and Instagram use audio transcription.
- Two-phase analysis (patterns adapted from the `live-fact-checker` reference study, see `REFERENCE_AUDIT.md`): overlapping 90s transcript windows identify specifically anchored claims with separate assertion/counterevidence queries → 12–20s pacing filter (default 14s) → sequential verification queue with primary + counterevidence `ddgs` searches, claimed-vs-found verdict prompts, and adaptive rate-limit backoff.
- Manifest V3 extension for Chrome and Firefox: popup URL detection, live status, auto-pausing overlay, clickable sources, speech synthesis, **Resume Video**, **Mute Voice**, and toggle persistence.
- Two independent popup actions: green **Scan This Video** (`/analyze` or `/analyze/stream`, fact-check/web-search only) and matching green **Detect Deepfake** (`POST /analyze-deepfake`, deepfake forensics only, no LLM key needed).
- Standalone deepfake detection samples up to 3 windows across the whole video (4s each), scores face crops with the Wvolf ViT classifier + FFT artifact score, checks MediaPipe lip-sync correlation when enough face frames are available, and late-fuses them into an honest verdict (`AUTHENTIC`, `SUSPICIOUS_MANIPULATION`, `DEEPFAKE_DETECTED`, or `NO_FACE_DETECTED`). Confident detections return a deepfake checkpoint that the overlay arms and displays with score/lip-sync badges. The popup shows a Forensics Telemetry Panel and verdict report for the deepfake run. (`GET /demo-timeline` remains a backend-only mock endpoint for API smoke tests; the extension has no demo overlay feature.)

## System Architecture

```mermaid
flowchart LR
  A[Browser Extension popup and on-video overlay] --> B[POST /analyze or /analyze/stream]
  A --> F[POST /analyze-deepfake]
  B --> C[Transcript layer Innertube timedtext or Whisper]
  B --> D[Fact-check 2-phase claims plus counterevidence search]
  F --> E[Deepfake forensics multi-window ViT plus FFT plus lip-sync]
  D --> A
  E --> A
  A --> G[Auto-pause overlay stickers plus voice readout]
```

## ML Evaluation & Benchmarks

Measured run (2026-12-16): local balanced subset of `Hemg/deepfake-and-real-images` (20 real + 20 fake, threshold 0.5, production `score_face_image` scorer = Wvolf ViT + FFT late fusion on CPU). Confusion matrix `[[TN=12, FP=8], [FN=0, TP=20]]` — every fake caught, 8 of 20 reals flagged (the fusion threshold trades specificity for perfect fake recall). Full artifacts in `backend/benchmark_results/` (`metrics_summary.json`, `confusion_matrix.png`, `roc_curve.png`). Note: the previous default ViT (`prithivMLmods`) scored inverted on this dataset (ROC-AUC 0.0175) and was demoted to fallback.

| Metric | Value |
| --- | --- |
| Accuracy | 0.800 |
| Precision | 0.714 |
| Recall | 1.000 |
| F1-Score | 0.833 |
| ROC-AUC | 0.985 |
| Latency (mean/sample) | 43.4 ms |

Reproduce (100/class streamed run):

```bash
cd backend
pip install -r requirements-ml.txt   # benchmark needs torch/datasets/scikit-learn (not in the core install)
python evaluate_benchmark.py --num-per-class 100
# Local balanced folder alternative:
python evaluate_benchmark.py --source local --local-data-dir ./eval_data --num-per-class 100
```

## Project structure

```text
doomCheck/
├── .github/
│   ├── workflows/          # ci.yml + release.yml (GH Releases + GHCR)
│   └── ISSUE_TEMPLATE/
├── backend/
│   ├── main.py             # FastAPI app (/analyze, /analyze/stream, /analyze-deepfake, /health)
│   ├── transcript_service.py
│   ├── factcheck_service.py
│   ├── deepfake_service.py
│   ├── evaluate_benchmark.py
│   ├── ytdlp_utils.py      # shared yt-dlp player-client/cookie options
│   ├── scripts/prefetch_models.py  # Docker build: bakes pinned models into the image
│   ├── tests/              # offline pytest suite
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── extension/              # Manifest V3 (Chrome + Firefox)
│   ├── manifest.json
│   ├── popup.html / popup.css / popup.js
│   ├── content.js / overlay.css
│   ├── stickers.js         # sticker catalog (PNG map + inline SVG fallback)
│   └── assets/             # stickers/*.png (die-cut art) + icon.svg
├── docs/
│   └── REFERENCE_AUDIT.md
├── scripts/
│   └── package_extension.sh  # deterministic .zip/.xpi + SHA256SUMS
├── docker-compose.yml    # one-command backend: docker compose up --build -d
├── run.ps1 / run.sh      # one-click wrappers around docker compose (health-checked)
├── LICENSE                 # MIT
└── README.md
```

## Local Development Setup

Use Python 3.10–3.12 (3.11 or 3.12 recommended). `ffmpeg` is optional but helps yt-dlp with some streams. First transcription run downloads the faster-whisper `base` model (~150 MB) from Hugging Face.

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt          # core API/transcript/search deps
pip install -r requirements-ml.txt       # + heavy local ML (torch/transformers/mediapipe) for local ViT & benchmark; skip for HF-token mode
cp .env.example .env                 # Windows: copy .env.example .env
# edit .env with your LLM settings
python main.py
```

The API listens on `http://127.0.0.1:8000` (interactive docs at `/docs`). `uvicorn main:app --host 127.0.0.1 --port 8000` works too.

`GET /health`, `GET /demo-timeline` (API smoke fixture), and `POST /analyze-deepfake` work without an LLM key. `POST /analyze` and `POST /analyze/stream` need one OpenAI-compatible provider configured in `backend/.env`:

| Provider | `LLM_BASE_URL` | `LLM_MODEL` example |
| --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | `openai/gpt-4o-mini` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` |
| Local (Ollama) | `http://127.0.0.1:11434/v1` | `qwen2.5:7b` (any non-empty `LLM_API_KEY`, e.g. `local`) |

Important backend notes:

- `yt-dlp` uses the `web_safari` + `visionos` YouTube player clients to avoid "Sign in to confirm you're not a bot" blocks. If YouTube still blocks your IP (or for login-gated X/Instagram posts), set `YTDLP_COOKIES_FROM_BROWSER=chrome` (or `edge`/`firefox`, optionally `chrome:Default`) or export a Netscape-format cookies file and point `YTDLP_COOKIES_FILE` at it in `.env`. `YTDLP_YOUTUBE_PLAYER_CLIENTS` can override the client list without a code change.
- There is no caching of any kind: no SQLite timeline cache, no refresh-bypass flag, no rescan button. Every scan is fresh and live, so a healthy extension-supplied transcript hint (>=10 segments) is used instantly with no shared-cache poisoning risk. (`backend/doomfilter.db`, if an old checkout still has one, is simply never read again; delete it freely.)
- Providers: pure OpenCode Go, pure Groq, or hybrid via `LLM_FAST_BASE_URL`/`LLM_FAST_API_KEY`/`LLM_FAST_MODEL` (Phase 1 only; each defaults to its `LLM_*` counterpart). Reasoning params and generous token budgets apply only to reasoning endpoints (OpenCode Go); Groq-class endpoints get lean budgets (`LLM_MAX_TOKENS_PHASE1/2` override). `PART_CONCURRENCY` (default 3) fans out Parts 2-N; Part 1 always arms first. Groq Whisper (`GROQ_API_KEY`) uses `/audio/translations` + `whisper-large-v3` after 16kHz/32kbps downsampling, falling through to local `faster-whisper` (`task=translate`). See the provider presets in `backend/.env.example`.
- Optional tuning lives in `.env.example`: `TRIGGER_MIN_SPACING_SEC` (clamped 12–20, default 14), `MAX_TRIGGERS` (default 20), `LLM_TIMEOUT_SEC`, `LLM_BATCH_MAX_CHARS`, `TRANSCRIPT_WINDOW_SEC`/`TRANSCRIPT_OVERLAP_SEC` (defaults 90/15), `VERIFICATION_DELAY_SEC`, `VERIFICATION_MAX_RETRIES`, `RATE_LIMIT_BASE_DELAY_SEC`/`RATE_LIMIT_MAX_DELAY_SEC`, `WHISPER_MODEL`, `YTDLP_COOKIES_FILE`, `YTDLP_COOKIES_FROM_BROWSER`, `YTDLP_YOUTUBE_PLAYER_CLIENTS`, plus access: `CORS_ALLOW_ORIGINS` (exact-origin override list), `DOOMFILTER_API_KEY` (optional `X-API-Key` enforcement on `POST /analyze`; empty = off), `ANALYZE_RATE_LIMIT_PER_MIN` (per-IP sliding window, default 10, `0` disables, HTTP 429 + `Retry-After`), `YOUTUBE_INNERTUBE_CLIENT_VERSION` (default `20.10.38`), plus V2: `DEEPFAKE_ENABLED`, `HF_TOKEN` (HF Inference API mode), `DEEPFAKE_VIT_MODEL`/`DEEPFAKE_FALLBACK_MODEL` (Wvolf primary, prithiv fallback), `DEEPFAKE_WINDOW_SEC`, `DEEPFAKE_FRAMES`, `DEEPFAKE_TARGET_HEIGHT` (default 720), `DEEPFAKE_SCAN_WINDOWS` (default 3), `DEEPFAKE_LIP_RMS_THRESHOLD`, `DEEPFAKE_THRESHOLD`.
- Reference-study upgrades: the extension passively captures live captions (hybrid debounce + window) and can fetch signed timedtext in the YouTube page (MAIN world) as a fallback hint for the backend. See `docs/REFERENCE_AUDIT.md` for what was adopted, adapted, or intentionally not copied (no side panel; backend Whisper instead of browser Whisper).

Quick API checks:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://www.youtube.com/watch?v=aircAruvnKk"}'
# every scan is always fresh/live -- there is no cache to bypass

curl -X POST http://127.0.0.1:8000/analyze-deepfake \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://www.youtube.com/watch?v=aircAruvnKk"}'
# independent deepfake-only pipeline; does not need an LLM key
```

## Tests, lint & releasing

```bash
# from repo root, with the backend venv active (CI installs requirements.txt core deps)
ruff check backend/
python -m pytest backend/tests -q
npx --yes web-ext lint --source-dir=extension --warnings-as-errors
./scripts/package_extension.sh v1.0.0   # deterministic dist/ + SHA256SUMS.txt (gitignored)

# Cut a release: GitHub Release (zip/xpi) + GHCR Docker image publish automatically
git tag v1.0.0
git push origin v1.0.0
```

## 2. Load the extension

**Chrome / Edge (Chromium)**

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension` folder (or unzip the release `.zip` and select that folder).
3. Pin DoomFilter to the toolbar.

**Firefox**

1. Open `about:debugging#/runtime/this-firefox`.
2. Click **Load Temporary Add-on…** and select `extension/manifest.json`.

## 3. Use it

1. Start the backend and open a YouTube, X/Twitter, or Instagram video.
2. Click the DoomFilter toolbar icon. The popup shows the active tab URL and its platform.
3. Click **Scan This Video** to fact-check claims against live web search. The status indicator moves through `Fetching transcript...` → `Cross-checking sources...` → `Armed: X checkpoints ready`.
4. Optionally click **Detect Deepfake** to run the separate deepfake-only pipeline. It samples up to 3 windows across the whole video, fills the Forensics Telemetry Panel (face integrity, lip-sync, score) and verdict report, and arms a deepfake checkpoint when manipulation is detected. It does not run fact-check/web search and needs no LLM key.
5. Close the popup and keep watching. At each checkpoint the video pauses, the verdict card appears over the player, and the voice script is read aloud. Use **Resume Video** (or `Esc`) to continue and **Mute Voice** to stop/mute speech without resuming.
6. The **Auto-Pause & Voice Readout** toggle persists via extension storage. Turning it off while a card is open closes the card and releases the pause.

Behavior details:

- The content script finds the largest visible `<video>`, including inside open shadow roots, and re-checks on DOM mutations and SPA navigation.
- A checkpoint fires only when `video.currentTime` is between `trigger_sec` and `trigger_sec + 1.5`. Each checkpoint fires once per playback; scrubbing backward before its timestamp resets it.
- The overlay mounts inside the fullscreen container when one exists. If the raw `<video>` itself is native-fullscreen (which cannot render DOM children), DoomFilter exits that fullscreen state so the card stays visible.
- Both Scan This Video and Detect Deepfake are enabled on individual video/post URLs (YouTube, X/Twitter, Instagram). Fact-check and deepfake state are kept separate in the popup and overlay.

## Verdicts and stickers

| Verdict | Meaning | Sticker |
| --- | --- | --- |
| `OUT_OF_CONTEXT` | Real quote/claim stripped of material context, date, speaker, or qualifier | `DOOM_CONTEXT` — “OUT OF CONTEXT” |
| `FALSE` | Contradicted or fabricated / cap | `HULK_NO_CAP` — “NO MORE CAP” |
| `MISLEADING` | Kernel of truth but distorted or cherry-picked | `TONY_DONT_LIE` — “DON'T LIE” |
| `VERIFIED` | Directly supported by live sources | `VERIFIED_SHIELD` — “FACTS CHECKED” |

## API response shape

`POST /analyze` and `/analyze/stream` return fact-check triggers only; deepfake forensics is represented by a skipped placeholder (`deepfake_status: "SKIPPED"`, verdict `DISABLED_FOR_FACTCHECK_MODE`) and is never run there.

`POST /analyze-deepfake` returns the independent deepfake analysis and optional deepfake checkpoint:

```json
{
  "url": "https://www.youtube.com/watch?v=...",
  "deepfake_status": "COMPLETED",
  "deepfake_analysis": {
    "status": "COMPLETED",
    "verdict": "AUTHENTIC",
    "reason": "Appears natural / authentic (ViT AI-score: 15%, FFT artifact score: 0%).",
    "deepfake_score": 0.13,
    "visual_vit_prob": 0.15,
    "fft_artifact_score": 0.0,
    "lip_sync_correlation": null,
    "lip_sync_status": "UNKNOWN",
    "sampled_window_sec": [78.0, 82.0],
    "frames_analyzed": 4,
    "windows_analyzed": [[0.0, 4.0], [39.0, 43.0], [78.0, 82.0]]
  },
  "deepfake_trigger": null,
  "triggers": []
}
```

A fact-check trigger looks like:

```json
{
  "id": "claim_1",
  "trigger_sec": 18.4,
  "verdict": "OUT_OF_CONTEXT",
  "sticker": "DOOM_CONTEXT",
  "headline": "Clip Missing Context",
  "claim": "Short quote of what was said",
  "explanation": "Clear 1-2 sentence explanation with original date/context.",
  "voice_script": "Short punchy spoken alert for text-to-speech.",
  "sources": [{ "title": "Source Title", "url": "https://..." }]
}
```

## V2 notes

- Fact-check and deepfake detection are independent pipelines. `POST /analyze` and `POST /analyze/stream` never download clips or run deepfake inference; `POST /analyze-deepfake` never needs an LLM key or transcript.
- The standalone deepfake pipeline probes the video duration and samples up to `DEEPFAKE_SCAN_WINDOWS` (default 3) evenly spread 4s windows across the whole video instead of a single claim-guided window. Set `DEEPFAKE_ENABLED=false` to skip clip download/inference entirely (analysis reports `SKIPPED`).
- The ViT model is the primary signal (Wvolf primary, prithiv fallback; 720p target height) with a small FFT auxiliary weight; lip-sync only contributes when at least 5 face frames with real mouth movement are available. The UI derives its risk label from the backend verdict and floors percentages so a sub-threshold score cannot round up to a misleading "REAL • 45%". On `DEEPFAKE_DETECTED` (or suspicious manipulation with lip-sync mismatch), `/analyze-deepfake` returns a high-priority deepfake checkpoint trigger that the overlay arms and displays with score/lip-sync badges.

- Claims with insufficient live-search evidence are skipped rather than labeled without support, so a scan can arm fewer checkpoints than claims spoken.
- The popup’s `Verifying claims...` status is a timed hint while the single `/analyze` request runs; the backend does not stream per-phase progress in V2.
- CORS allows only extension origins (`chrome-extension://`, `moz-extension://`) and loopback `http(s)` origins by default (override with `CORS_ALLOW_ORIGINS`); no credentials are accepted. Local runs bind `127.0.0.1`, and docker-compose publishes the port on loopback only (`127.0.0.1:8000:8000`), with all model weights baked into the image at build time (no download volume or host model cache needed). `GET /health` reports honest runtime state — `deepfake_status` is one of `ACTIVE_LOCAL`, `ACTIVE_HF_API`, `DISABLED`, or `DEGRADED_MISSING_DEPS`, plus `llm_configured` — and the popup footer renders it live (never hardcoded).
- Sticker badges are bundled die-cut PNGs (`extension/assets/stickers/*.png`, generated by `scripts/generate_stickers.py`) loaded via `extension/stickers.js` + `chrome.runtime.getURL`, with custom inline SVG fallbacks from the same catalog; the overlay never uses `innerHTML` for dynamic content. Dropping replacement PNGs with the same filenames into `assets/stickers/` swaps the art with zero code changes.

## Contributors

- **dishudhalwal12** — creator & maintainer (backend pipeline, extension, releases)
- **Pulkit Khowal** ([@Vishi2006](https://github.com/Vishi2006)) — deepfake pipeline, parallel execution, text/image endpoints (PR #1)
- **Divyanshu Saini** — initial commit author

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for details.
