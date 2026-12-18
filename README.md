<img src="extension/icons/icon128.png" alt="DoomFilter Logo" width="76" height="76" align="left" />

# DoomFilter / DoomCheck

**Multimodal misinformation & deepfake detection for YouTube, X, and Instagram — local dual-track forensics plus live internet-grounded fact-check checkpoints, right in the player.**
**Frames are captured in your browser and every scan runs 100% live on your own machine — no server scrapers, no stale cache.**

<br clear="both" />

<p align="center">
  <a href="https://www.youtube.com/watch?v=GsRZRENzRKk&autoplay=1" target="_blank" rel="noopener noreferrer">
    <img src="docs/assets/demo-preview.webp" alt="DoomFilter 1-Minute Demo — Click to Watch on YouTube" width="100%" />
  </a>
</p>
<p align="center">
  <sub><strong>Autoplaying preview — click to watch the full 1-minute demo with audio on YouTube</strong></sub>
</p>

Built for GDG on Campus NSEC Doomsnight 2026 · Tier 3: Doom's Protocol

[![CI](https://img.shields.io/github/actions/workflow/status/dishudhalwal12/doomCheck/ci.yml?branch=main&label=CI)](https://github.com/dishudhalwal12/doomCheck/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/dishudhalwal12/doomCheck?label=Latest%20Release)](https://github.com/dishudhalwal12/doomCheck/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Manifest V3](https://img.shields.io/badge/Manifest-V3-E11D48)](https://developer.chrome.com/docs/extensions/develop/concepts/architecture-overview)
[![GHCR Package](https://img.shields.io/badge/GHCR-doomcheck--backend-E11D48?logo=docker&logoColor=white)](https://github.com/dishudhalwal12/doomCheck/pkgs/container/doomcheck-backend)

> **GDG on Campus NSEC — Doomsnight ML Sprint 2026** · **Tier 3 / Level 3 Difficult (Doom's Protocol)** · **Problem Statement 04: Multimodal Misinformation & Deepfake Detection System**
>
> Live page: [dishudhalwal12.github.io/doomCheck](https://dishudhalwal12.github.io/doomCheck/)

Late one night you are scrolling YouTube or Instagram and a clip of a well-known political leader starts spreading fast, complete with a news ticker at the bottom, dramatic captions over the speaker, and thousands of shares before anyone has had time to check it. You pause it and try to verify the claim yourself, which turns into 15 minutes of rewinding, transcribing by ear, and digging through five browser tabs for the original speech. So you drop the clip into a single deepfake checker you found online, and it can flag a real TV news anchor as 99% fake, likely because YouTube compression, lower-thirds, and scrolling chyrons left artifacts all over the frame. The next clip is the reverse problem: a real face-swap slips through at a low score because an AI-art detector averaged its number into the pile and pulled the result down.

DoomFilter, powered by the Doom Check verification engine, does that check inside the player. You select the face and the seconds you doubt, click once, and get a verdict with sources without leaving the page or waiting on a server scraper to fetch the video. Frames are captured in your browser, and the analysis runs on your own machine through Docker.

### 4-modality coverage

| Modality | Supported | How Doom Check handles it |
| --- | --- | --- |
| **Video** | Yes | Browser-captured ROI frames scored locally, URL window sampling, live OpenCV face/item tracking HUD, plus transcript fact-check checkpoints |
| **Image** | Yes | Right-click image check and `POST /analyze-image`: face-swap + synthetic-artifact tracks and the C2PA/EXIF/XMP provenance scanner |
| **Text** | Yes | Selected-text check (`POST /analyze-text`) and full claim extraction from transcripts, verified against live sources with evidence-tier gating |
| **Audio** | Yes | Uploaded voice-note clone detection (`POST /analyze-audio`), video lip-sync synchrony, and Whisper ASR for caption-less videos |

## Where people use it

### Breaking TV news and debate clips on YouTube

Draw a box right over the speaker's face. The box gives DoomFilter a clean region to examine, so scrolling headlines, tickers, and ads at the edges of the frame stay out of the crop. Pick the exact 10-second stretch you doubt, run the scan, and the result covers both sides of the clip: whether the face looks manipulated, and whether the spoken claim checks out against sources you can click.

### Viral political reels on X and Instagram

The same buttons work on X posts and Instagram Reels even when the platform blocks an external download. Capture happens inside your browser, from the video already playing on the page, so a blocked download endpoint does not stop the scan.

### Forwarded images and voice notes

Right-click any suspicious image on the web and choose "Check Image for Deepfake" to inspect it for AI generation, face swaps, and hidden C2PA or EXIF metadata. For audio, drop a `.wav` or `.mp3` voice clip into the Advanced panel and Doom Check checks it for voice cloning. You can forward either kind of file to yourself, open it in the browser, and scan it there.

### Journalists, students, and everyday viewers

A live checkpoint pauses the video at the moment a questionable claim is spoken. The card shows a plain verdict tag, such as `NO CAP`, `STRAIGHT CAP`, `FACT BUT MISLEADING`, or `OUT OF CONTEXT`, along with the headline, a short explanation, and primary sources you can open immediately. A student checking a speech for class and a reporter checking a clip before quoting it both end up looking at the same sources before deciding what to believe.

## How Doom Check works

Naive detectors fail on real TV footage for mundane reasons. Broadcast clips get compressed, resized, captioned, watermarked, and re-encoded by the platform before you ever see them. A face model trained on clean crops reads that processing damage as manipulation evidence, so a real anchor can spike to 99.9% fake. Averaging unrelated scores creates the opposite failure: a detector built for AI-generated art has little to say about a face-swap, and folding its number into the average drags a genuine swap down toward "probably real." One number also cannot say which kind of fake you are looking at. A swapped face, a fully generated scene, a cloned voice, and a fabricated quote are four different problems, and each one needs its own evidence before we call it.

So Doom Check keeps separate tracks for separate jobs and requires agreement before it convicts anything.

### Flow chart

```mermaid
flowchart TD
    A["Browser video page<br/>YouTube, X, Instagram"]
    B{"Choose a mode"}
    A --> B
    B -->|"Fact Check + Checkpoints"| C["Browser transcript<br/>Sniffer / Native Panel / TextTracks"]
    C --> E["Claim extraction"]
    C -.->|"No captions found"| F["Fallback: backend audio / Whisper"]
    F --> E
    E --> G["Live search<br/>DDGS, Google News, Wikipedia"]
    G --> H["Verdict + 10-tag checkpoints<br/>Fullscreen HUD"]
    B -->|"ROI Box + Time Slider Deepfake"| I["ROI crop + range frames<br/>optional audio / lip-sync toggle"]
    I --> T["Live OpenCV Tracker (MV3 port)<br/>/track-opencv/* real-time face/item HUD"]
    I --> J["FastAPI backend"]
    T -->|"tracked box over the playing video"| A
    J --> K["Doom Check dual-track scoring<br/>Visual Core + Face-Swap Voter<br/>Synthetic Guard + Provenance"]
    J --> L["Cross-modal fact-check<br/>scoped transcript + live search"]
    K --> M["Fuse visual and spoken evidence"]
    L --> M
    M --> N["Live model_trace[]<br/>On-video verdict card"]
```

### Doom Check models and modules

| Module | What it does | Practical notes |
| --- | --- | --- |
| **Doom Check Visual Core** | Primary face-forensics backbone: a CLIP ViT-L/14 face-forensics model running locally on Apple Silicon MPS, chosen for strong cross-generator generalization on compressed social video. It crops with 28% face padding around the facial boundary, which catches blending artifacts along the jaw and cheeks where a swap usually leaves its edge. | About 47 ms per crop warm on Apple Silicon MPS, 113 ms on CPU |
| **Doom Check Face-Swap Voter** | Independent ViT face-swap corroborator and calibrated tiebreaker on the face-swap track. Compression damage on broadcast footage can spike a single score, so this independent voter has to agree before the track carries weight. | Prevents single-model broadcast spikes from becoming a verdict on their own |
| **Doom Check Synthetic Guard** | Dedicated SigLIP2 / diffusion-artifact detector kept on its own AI-generation track, isolated from the face-swap track. Its score stays out of the face-swap average, and a clean guard score stays out of the swap verdict. | No cross-family dilution in either direction |
| **Doom Check Provenance Scanner** | Zero-dependency binary C2PA, EXIF, and XMP parser plus a platform AI-disclosure reader. It separates a genuine camera C2PA credential (for example a Pixel `digitalCapture` signature) from generative markers such as `TrainedAlgorithmicMedia`. | Works on the raw media bytes |
| **Doom Check Voice & Lip-Sync** | Optional targeted check for spoken clips and uploaded voice notes. On video it compares speech against mouth movement over time. On an uploaded `.wav` or `.mp3` it checks the voice itself for cloning artifacts. | Fail-soft, and off by default for speed |
| **Doom Check Live Tracker (OpenCV)** | Native OpenCV real-time face/item tracking over the MV3 port (`/track-opencv/*`), drawing the tracked box live over the playing video. Strict zero-fallback transparency: if tracking cannot run, the HUD says so instead of faking a box. | 15-20 FPS-class HUD updates on MPS |
| **Doom Check Cross-Modal Fact-Check Engine** | Browser-first caption extraction (sniffed timedtext, native transcript panel, live captions) with an Apple Silicon MPS `faster-whisper` ASR fallback (`condition_on_previous_text=False` anti-loop decoding, VAD-filtered) plus live multi-source search grounding across DuckDuckGo, Google News, and Wikipedia. It also cross-verifies deepfake clips: the spoken claim can dampen or boost the visual verdict. | Browser captions typically land in under 500 ms when the panel harvest succeeds; a documented real speech calms a borderline visual score, while a known parody or a claim that contradicts the record raises confidence in a fake verdict |

We built a calibrated local engine instead of calling a black-box API because the scans involve your browser frames and your viewing. Frames stay on your machine. Deepfake scans need no LLM key and carry no per-scan API bill. The Docker image ships pinned module revisions (`MODEL_REVISIONS` in `backend/deepfake_service.py`, baked in by `backend/scripts/prefetch_models.py`), so the weights you run today are the weights you run next month, offline. Every module writes what it did into `model_trace[]`, and a module that could not run shows up there as missing or errored. Nothing silently falls back to a guessed score.

A scan runs in a few steps. You mark a face region, or skip the box and scan the full frame, and pick the seconds you doubt. The extension captures frames from the playing video in the page, with no download, and the backend scores those frames; a URL-only call instead samples short windows spread across the whole video. Faces are located first, the Visual Core and Face-Swap Voter score the crops, the Synthetic Guard scores generation signs, and the Provenance module reads the frame bytes. For a YouTube claim, the transcript for your selected window comes from the browser's own caption data, typically in under 2 seconds, which sidesteps the server-side 429 and 400 walls that caption scrapers hit. The Fact-Check Engine then searches what was said in that window and cross-checks it against live sources. When the fused evidence clears the bar, the video pauses at a checkpoint and the card shows the verdict, the score, the per-module trace, and clickable sources, with a voice readout you can mute.

Video verdicts are deliberately hard to earn. `AUTHENTIC` means the checks that could run found nothing suspicious. Treat it as a probability judgement about the available evidence. `SUSPICIOUS_MANIPULATION` means some evidence of manipulation turned up below the conviction bar, so no deepfake checkpoint is armed on the visual score alone. `DEEPFAKE_DETECTED` requires a median score of at least 0.78 across frames plus agreement from at least two independent module families, with a stricter bar again for verified accounts. When no face or no usable frames are available, the answer is `NO_FACE_DETECTED`, `UNKNOWN`, `FAILED`, or `SKIPPED` depending on what went wrong.

Fact-check verdicts carry their own tags and stickers:

| Tag | What it means | Sticker |
| --- | --- | --- |
| `VERIFIED` | Directly supported by live sources | `VERIFIED_SHIELD`, "FACTS CHECKED" |
| `FALSE` | Contradicted by live sources, or fabricated | `HULK_NO_CAP`, "NO MORE CAP" |
| `MISLEADING` | A kernel of truth, distorted or cherry-picked | `TONY_DONT_LIE`, "DON'T LIE" |
| `OUT_OF_CONTEXT` | A real quote or claim stripped of material context, date, speaker, or qualifier | `DOOM_CONTEXT`, "OUT OF CONTEXT" |

Claims with insufficient live-search evidence are skipped instead of labeled without support, so a scan can arm fewer checkpoints than claims spoken.

## Approach: why this architecture works

Face-swaps and AI-generated media are scored on separate tracks and are never averaged into one pool. The face-swap track combines the Visual Core with the Face-Swap Voter, the Synthetic Guard reports AI generation on its own, and the FFT grid score only breaks ties as a minor signal. Verified accounts face a stricter bar, and verified status never replaces the corroboration rule: at least two independent families still have to agree before a clip is called a deepfake.

Every deepfake scan is paired with a fact-check of the spoken words in the same time window. That pairing keeps real news clips with borderline visual jitter at `AUTHENTIC` (15.3%, 23.4%, and 38.9% in our live logs) while a known face-swap stays at 91.0% to 93.1%. A documented speech gives the visual score less room to convict on compression artifacts alone, and a claim that contradicts the record pushes confidence the other way.

Each result carries a `model_trace[]` entry per module with its status (`ran`, `skipped`, or `error`) and its latency, so a missing signal is visible in the response instead of being filled in with a guess. If a module cannot load or its toggle is off, the trace says so, and the verdict is built from the modules that ran.

The weights are pinned by revision (`MODEL_REVISIONS` in `backend/deepfake_service.py`) and baked into the Docker image, so `docker compose up --build -d` produces the same offline setup on every machine. The test suite backs that up: 252 pytest checks pass in both full-ML and core-only (transformers-blocked) CI modes, alongside the extension harness and lint results in the measured numbers below.

## Data processing and feature engineering

The pipeline is built to throw away the parts of a frame that lie about manipulation before any model sees them:

- **Rendered-video ROI geometry** (`computeRenderedVideoRect` in the extension): the user's box is mapped onto the actually-rendered video rect, so TV chyrons, news tickers, lower-thirds, and letterboxing outside the selected region never enter the crop.
- **Face geometry with 28% facial-boundary padding**: crops expand past the detected face by 28% of the face box, preserving the jaw and cheek blend boundaries where face-swaps usually leave their edge, instead of cropping them away.
- **Laplacian sharpness gating (`sharp_ffpp`)**: face crops below the Laplacian-variance sharpness bar are rejected as evidence, so motion-blurred or tiny faces cannot convict or acquit — the scan abstains on unexaminable frames.
- **Frequency-domain tiebreaker**: an FFT grid-artifact score acts only as a small tiebreaker bonus in fusion, never as a denominator that can veto a track.
- **Binary provenance features**: a zero-dependency byte scan extracts C2PA/JUMBF presence, `digitalCapture` camera credentials, and generative markers (`TrainedAlgorithmicMedia`, `c2pa.ai_generative`, tool signatures) straight from the media bytes — bare vendor names are deliberately not matched.
- **VAD-filtered Whisper segmentation** for the ASR fallback: voice-activity filtering strips silence before decoding, anti-loop settings (`condition_on_previous_text=False`, repetition penalty) stop degenerate repetition loops, and a 60s wall-clock ceiling bounds every transcription.
- **Temporal partitioning and pacing**: transcripts are split into 4-5 parts processed in parallel lane order, claims are paced at 18s minimum spacing, and a **3-tier evidence gate** (confidence floor 0.35; direct / indirect / absent tiers) decides verdicts only from live evidence — absent evidence skips the claim instead of guessing.

## Measured results

First, the reproducible offline ablation. `python backend/scripts/evaluate_benchmark.py` feeds curated per-model score profiles taken from verified live logs through the real `fuse_dual_track_scores` and `inspect_media_provenance` functions — no downloads, no inference, deterministic, well under 2s:

| System | Accuracy | False-Positive Rate (FPR) | Recall | Mean Real-vs-Fake Separation Margin |
| --- | --- | --- | --- | --- |
| Baseline (Wvolf alone, threshold 0.78) | 40.0% | 80.0% | 60.0% | -0.221 |
| Doom Check Dual-Track + Cross-Modal Fusion | 100.0% | 0.0% | 100.0% | +0.699 |

The suite covers four real broadcast clips where the legacy single detector spikes to 0.970-0.999 (**100% false positives** on the baseline vs **0.131, 0.153, 0.234, 0.389 → `AUTHENTIC`** under fusion), two known face-swap deepfakes (`cQ54GDm1eL0` **91.0%**, `EmXDVPaS-PQ` **94.1%** → `DEEPFAKE_DETECTED`), generative-C2PA vs authentic Pixel camera provenance (zero false positives on genuine camera metadata), and both no-dilution guards (AI-art 0.0 does not dilute a 0.94 face-swap, and vice versa).

These are live numbers from this repo's own testing on real platform video, not a benchmark suite result.

| Test | Result |
| --- | --- |
| Real broadcast clips on YouTube (`sV7Yzwa2ww4`, `WFc6t-c892A`) | **13.1%**, **15.3%**, **23.4%**, and **38.9%** → `AUTHENTIC`, even when a single naive detector spiked to **99.9%** on the same footage |
| Known face-swap deepfakes (`cQ54GDm1eL0`, `EmXDVPaS-PQ`) | **91.0%** and **94.1%** → `DEEPFAKE_DETECTED` |
| Speed | **~47 ms** per face crop warm on Apple Silicon MPS (**113 ms** on CPU); a typical region scan finishes in 2 to 4 seconds; browser transcript-panel harvest lands in **under 500 ms** on a healthy page (162 segments in 481 ms in live logs); MPS Whisper transcribes a 5.5-minute clip in **~4.5s**; live OpenCV HUD tracking runs at **15-20 FPS** |
| Reliability | **252** automated backend tests passing in both full-ML and core-only (transformers-blocked) CI modes, extension harness suites passing, **0 errors / 0 warnings** on Firefox `web-ext lint`, **0** `innerHTML` calls in the extension, **0** persistent cache staleness because every scan runs 100% live |

**Honest limitations.** Social platforms strip C2PA/EXIF metadata on re-encode, so missing provenance never proves authenticity — absence of evidence abstains rather than acquits. A single model family alone can never convict (it caps at `SUSPICIOUS_MANIPULATION`), which trades some recall on lone-signal clips for the near-zero false-positive rate above. Fact-check recall depends on live search evidence: claims whose sources cannot be found in English or Hindi search results are skipped, not guessed. And the LLM claim extractor can return empty lists on noisy ASR transcripts (especially non-English Whisper output), so a caption-less, non-English video may arm fewer checkpoints than it spoke claims.

An older offline benchmark still lives in `backend/benchmark_results/` and is worth knowing about for its limits. It measured the legacy face scorer alone on a local balanced set of 20 real and 20 fake images: accuracy 0.800, precision 0.714, recall 1.000, F1 0.833, ROC-AUC 0.985, at 43.4 ms per sample. Every fake was caught and 8 of 20 real images were flagged, which is exactly the false-positive habit the live fused verdict above was built to fix. The live `POST /analyze-deepfake` verdict uses the multi-track fusion in this README, so the two scores are not comparable. To rerun it with 100 images per class:

```bash
cd backend
pip install -r requirements-ml.txt
python evaluate_benchmark.py --num-per-class 100
```

## Quick start

You need the backend and the extension. The backend is a FastAPI service on `http://127.0.0.1:8000`. The extension is Manifest V3 for Chrome, Brave, Edge, and Firefox. Deepfake detection needs no API key. Fact-checking needs one OpenAI-compatible LLM provider configured in `backend/.env`, covered below.

### Fastest way: extension release plus Docker backend

Download the extension from the [latest release](https://github.com/dishudhalwal12/doomCheck/releases/latest):

- Chrome, Brave, or Edge: download `doomfilter-chrome-*.zip`, unzip it, open `chrome://extensions`, enable Developer mode, click Load unpacked, and select the unzipped folder.
- Firefox: download `doomfilter-firefox-*.xpi`, unzip it, open `about:debugging#/runtime/this-firefox`, click Load Temporary Add-on, and pick `manifest.json` inside the unzipped folder.

For the backend, install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and make sure it is running. On Windows that means the WSL 2 backend, and any recent version with Compose v2 works. Then from the repo root, run one command:

```bash
./run.sh
```

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

```bash
docker compose up --build -d
```

All three do the same job. The wrappers create `backend/.env` from `backend/.env.example` if it is missing, build the image, start the backend, and wait until `http://127.0.0.1:8000/health` answers. The image bakes every Doom Check module in at a pinned revision, along with the face tracker and the Whisper transcript fallback (see `backend/scripts/prefetch_models.py` and `MODEL_REVISIONS` in `backend/deepfake_service.py`), so the container runs fully offline with the same weights and scoring flow as a local ML install. The first build downloads several GB of dependencies and models and takes a while. Later starts reuse the cache and are fast. Check it any time with:

```bash
curl http://127.0.0.1:8000/health
```

To manage it: `docker compose logs -f backend` for logs, `docker compose down` to stop, and `docker compose up --build -d` to rebuild after pulling new code.

Release builds also publish a ready-made image, which may lag the current branch:

```bash
docker run -p 127.0.0.1:8000:8000 --env-file backend/.env ghcr.io/dishudhalwal12/doomcheck-backend:latest
```

A few startup problems come up regularly:

- Docker says the daemon is not running. Start Docker Desktop, wait until the engine is ready, then rerun the same command.
- Port 8000 is already in use. Stop the other process, or run `docker compose down` first if an older DoomFilter container is holding it.
- The first build fails partway. Check your network connection, then rerun the same command. Completed layers are cached, so the retry picks up where it stopped.

### Backend locally, without Docker

Use Python 3.10 to 3.12, with 3.11 or 3.12 recommended. `ffmpeg` is optional but helps `yt-dlp` with some streams, and the first transcription run downloads the Whisper `base` model (about 150 MB) if you use the local transcription fallback.

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-ml.txt
cp .env.example .env
cd ..
./scripts/run_backend.sh
```

On Windows, activate with `.venv\Scripts\activate` and copy the env file with `copy .env.example .env`. The `requirements-ml.txt` file adds the heavy local ML stack (torch, transformers, mediapipe) for local scoring and the benchmark. Skip it if you plan to score face crops through the optional `HF_TOKEN` mode instead, and the core API still runs.

`./scripts/run_backend.sh` is the canonical local launcher. It uses `backend/.venv`, puts Homebrew on your PATH so `yt-dlp` finds Deno or Node for YouTube's JS challenges, stops any existing listener on port 8000 so exactly one server is running your current code, tees output to `/tmp/doomfilter-backend.log`, and waits for `/health` before reporting ready. Running `python main.py` from `backend/`, or `uvicorn main:app --host 127.0.0.1 --port 8000`, works too. Interactive API docs sit at `http://127.0.0.1:8000/docs`.

There is no scan cache, local or otherwise. No SQLite timeline file is read, there is no force-refresh flag, and there is no rescan button. Every scan runs against live captions and live search results, so a healthy transcript hint from the extension gets used immediately and a stale timeline can never come back.

### Extension from this repo

If you would rather load the extension straight from a clone:

1. Chrome, Brave, or Edge: open `chrome://extensions`, enable Developer mode, click Load unpacked, and select the `extension` folder in this repo. Pin DoomFilter to the toolbar.
2. Firefox: open `about:debugging#/runtime/this-firefox`, click Load Temporary Add-on, and select `extension/manifest.json`.

### Configure `backend/.env`

Copy `backend/.env.example` to `backend/.env` and fill in one OpenAI-compatible provider for fact-checking. Never commit `backend/.env`. It is git-ignored and stays on your machine. Deepfake detection, image checks, and voice-note checks all work with no LLM key at all.

| Provider | `LLM_BASE_URL` | `LLM_MODEL` example |
| --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | `openai/gpt-4o-mini` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` |
| Local with Ollama | `http://127.0.0.1:11434/v1` | `qwen2.5:7b`, with any non-empty `LLM_API_KEY` such as `local` |

The full commented list of knobs lives in `backend/.env.example`. The ones people touch most:

- Fact-check pacing and size: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_SEC`, `LLM_BATCH_MAX_CHARS`, `LLM_MAX_TOKENS_PHASE1`, `LLM_MAX_TOKENS_PHASE2`, `PART_CONCURRENCY`, `PHASE2_CONCURRENCY`, `PHASE2_BATCH_SIZE`, `TRIGGER_MIN_SPACING_SEC`, `MAX_TRIGGERS`, `TRANSCRIPT_WINDOW_SEC`, `TRANSCRIPT_OVERLAP_SEC`, `VERIFICATION_DELAY_SEC`, `VERIFICATION_MAX_RETRIES`, and the rate-limit backoff pair `RATE_LIMIT_BASE_DELAY_SEC` / `RATE_LIMIT_MAX_DELAY_SEC`. Hybrid setups can split the work with `LLM_FAST_BASE_URL`, `LLM_FAST_API_KEY`, and `LLM_FAST_MODEL`, which each default to their `LLM_*` counterpart. Provider presets A to D in the example file are copy-paste ready, and explicit env values always win over the preset behavior.
- Transcription: `WHISPER_MODEL`, `WHISPER_BACKEND`, `SPARSE_CAPTION_WHISPER_FALLBACK`, and `GROQ_API_KEY` for the Groq Whisper fallback. On YouTube the backend tries English and Hindi caption tracks first, then any-language captions, then signed caption tracks through the player data, then a caption hint supplied by the extension, and finally `yt-dlp` plus local Whisper. `yt-dlp` uses the `web_safari` and `visionos` player clients by default to avoid "Sign in to confirm you're not a bot" blocks. If YouTube still blocks your IP, or a post on X or Instagram needs a login, set `YTDLP_COOKIES_FROM_BROWSER=chrome` (or `edge`, `firefox`, or `safari`, optionally with a profile such as `chrome:Default`), or export a Netscape-format cookies file and point `YTDLP_COOKIES_FILE` at it. `YTDLP_YOUTUBE_PLAYER_CLIENTS` overrides the client list without a code change, and `YOUTUBE_INNERTUBE_CLIENT_VERSION` tracks YouTube's rotation of that client.
- Deepfake service: `DEEPFAKE_ENABLED=false` turns the whole service off and reports `SKIPPED`. Sampling is tuned with `DEEPFAKE_SCAN_WINDOWS`, `DEEPFAKE_WINDOW_SEC`, `DEEPFAKE_FRAMES`, `DEEPFAKE_TARGET_HEIGHT`, `DEEPFAKE_THRESHOLD`, and `DEEPFAKE_LIP_RMS_THRESHOLD`. The module override variables are `DEEPFAKE_VIT_MODEL`, `DEEPFAKE_FALLBACK_MODEL`, `DEEPFAKE_SECONDARY_MODEL`, `AI_IMAGE_DETECTOR_MODEL`, and `AUDIO_DEEPFAKE_MODEL`; set any of them to `off`, `false`, `none`, or `0` to disable that module, and `WHISPER_MODEL` does the same job for Whisper. Local weight locations are `DEEPFAKE_FFPP_MODEL_PATH`, `DEEPFAKE_FACELANDMARKER_MODEL_PATH`, `DEEPFAKE_YUNET_MODEL_PATH`, and `DEEPFAKE_MODEL_CACHE_DIR`. `RAIW_SOURCE_CLASSIFY_WEIGHTS=off` disables the Synthetic Guard's source classifier, `DEEPFAKE_FFPP_ENABLED=false` disables one face-swap signal inside the Face-Swap Voter, `DEEPFAKE_MODEL_FAILURE_COOLDOWN_SEC` controls how long a failed module load waits before a retry, and `HF_TOKEN` switches face-crop scoring to the Hugging Face Inference API to save local RAM, with the local secondary modules skipped in that mode. Docker sets the baked model paths for you.
- Access: `CORS_ALLOW_ORIGINS` overrides the default allow list, which permits extension origins (`chrome-extension://`, `moz-extension://`) and loopback `http(s)` origins only, with no credentials accepted. `DOOMFILTER_API_KEY` turns on optional `X-API-Key` enforcement for `POST /analyze` and stays off when empty. `ANALYZE_RATE_LIMIT_PER_MIN` sets a per-IP sliding window on that endpoint, default 10 per minute, with `0` disabling it. `TAVILY_API_KEY` adds a search source alongside the default web search when set. `LOG_LEVEL` controls backend log verbosity.

### Use it on a video

1. Start the backend, then open a YouTube, X, or Instagram video.
2. Click the DoomFilter toolbar icon. The popup shows the active tab URL and platform, and its footer shows live backend health from `GET /health` rather than a hardcoded state.
3. Click **Scan This Video** to fact-check spoken claims against live search. The status moves through fetching the transcript and cross-checking sources, then reports how many checkpoints are armed. On YouTube, draw a box over the speaker and pick the stretch you doubt to get a region-scoped scan with a verdict and sources for that window. The transcript for that window is harvested in the browser, typically in under 2 seconds.
4. Click **Detect Deepfake** for the separate forensics pipeline. It needs no LLM key and runs no web search. You get a verdict report, the per-module telemetry panel, and a checkpoint at the riskiest moment when manipulation is detected.
5. Close the popup and keep watching. At each checkpoint the video pauses, the verdict card appears, and the voice script reads aloud. Resume Video or `Esc` continues playback. Mute Voice stops the readout without resuming. The Auto-Pause and Voice Readout toggle persists in extension storage, and turning it off while a card is open closes the card and releases the pause.

The content script looks for the largest visible video on the page, including inside open shadow roots, and re-checks after DOM changes and SPA navigation, so it keeps up with feeds that swap players as you scroll. A checkpoint fires only while playback is inside its 1.5-second window and fires once per pass. Scrubbing back before a checkpoint's timestamp re-arms it. The overlay mounts inside the fullscreen container when one exists, and if the video element itself is in native fullscreen, which cannot render page elements, DoomFilter exits that fullscreen state so the card stays visible.

## API notes

`GET /health` and `GET /demo-timeline` work with no LLM key, and so does every deepfake endpoint. `POST /analyze` and `POST /analyze/stream` need a configured provider. The fact-check endpoints never run deepfake inference; their response carries a skipped deepfake placeholder. `POST /analyze-deepfake` never needs a transcript or a key and samples up to 3 windows spread across the whole video for a URL-only scan, or scores the frames your browser captured when you send them. If frames were sent and every one is invalid, the backend returns `FAILED` instead of silently downloading the video as a fallback. `POST /analyze-image` powers the right-click image check, and `POST /analyze-audio` powers the Advanced panel voice clip check, capped at a 15 MB upload decoded to 16 kHz mono with the first 10 seconds analyzed. The design notes behind the transcript and verification pipeline, including what was adopted or deliberately not copied from a reference study, are in [docs/REFERENCE_AUDIT.md](docs/REFERENCE_AUDIT.md).

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://www.youtube.com/watch?v=aircAruvnKk"}'

curl -X POST http://127.0.0.1:8000/analyze-deepfake \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://www.youtube.com/watch?v=aircAruvnKk"}'
```

A deepfake scan returns its analysis plus an optional checkpoint trigger:

```json
{
  "url": "https://www.youtube.com/watch?v=...",
  "deepfake_status": "COMPLETED",
  "deepfake_analysis": {
    "status": "COMPLETED",
    "verdict": "AUTHENTIC",
    "reason": "Likely REAL: no signs of a face-swap or AI-generated manipulation were detected.",
    "deepfake_score": 0.12,
    "visual_vit_prob": 0.12,
    "face_swap_score": 0.12,
    "ai_generated_score": 0.1,
    "fft_artifact_score": 0.0,
    "models_used": ["Doom Check Visual Core", "Doom Check Face-Swap Voter", "Doom Check Synthetic Guard"],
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

Scores that could not be computed come back as `null`, and the responsible module is absent from `models_used` and recorded in `model_trace[]` with its status. A fact-check trigger carries the fields the overlay renders:

```json
{
  "id": "claim_1",
  "trigger_sec": 18.4,
  "verdict": "OUT_OF_CONTEXT",
  "sticker": "DOOM_CONTEXT",
  "headline": "Clip Missing Context",
  "claim": "Short quote of what was said",
  "explanation": "Clear 1-2 sentence explanation with original date and context.",
  "voice_script": "Short punchy spoken alert for text-to-speech.",
  "sources": [{ "title": "Source Title", "url": "https://..." }]
}
```

## Project structure

```text
doomCheck/
├── .github/
│   ├── workflows/          # ci.yml + release.yml (GitHub Releases + GHCR)
│   └── ISSUE_TEMPLATE/
├── backend/
│   ├── main.py             # FastAPI app (/analyze, /analyze/stream, /analyze-deepfake, /health)
│   ├── transcript_service.py
│   ├── factcheck_service.py
│   ├── deepfake_service.py  # Doom Check engine: visual forensics, provenance, lip-sync, image and audio checks
│   ├── evaluate_benchmark.py
│   ├── ytdlp_utils.py      # shared yt-dlp player-client and cookie options
│   ├── scripts/prefetch_models.py  # Docker build: bakes pinned modules into the image
│   ├── scripts/evaluate_benchmark.py  # offline Baseline-vs-Doom-Check ablation (no downloads)
│   ├── tests/              # offline pytest suite and extension harnesses
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── extension/              # Manifest V3 (Chrome + Firefox)
│   ├── manifest.json
│   ├── popup.html / popup.css / popup.js
│   ├── content.js / overlay.css / roi_utils.js
│   ├── stickers.js         # sticker catalog (PNG map + inline SVG fallback)
│   └── assets/             # stickers/*.png (die-cut art) + icon.svg
├── docs/
│   ├── index.html           # GitHub Pages judging page (Doomsnight Tier 3 PS 04)
│   └── REFERENCE_AUDIT.md
├── scripts/
│   ├── run_backend.sh      # canonical local backend launcher
│   └── package_extension.sh  # deterministic .zip/.xpi + SHA256SUMS
├── docker-compose.yml      # one-command backend: docker compose up --build -d
├── run.ps1 / run.sh        # one-click Docker wrappers (health-checked)
├── LICENSE                 # MIT
└── README.md
```

## Reproducibility and 8-minute demo

Everything below runs from a fresh clone. No step needs a cloud GPU: the Docker image bakes every model in at a pinned revision and runs fully offline.

**(a) One-command offline Docker backend**

```bash
./run.sh        # macOS/Linux
# or: powershell -ExecutionPolicy Bypass -File .\run.ps1   (Windows)
# or: docker compose up --build -d
curl http://127.0.0.1:8000/health   # expect deepfake_status ACTIVE_LOCAL
```

**(b) Local dev backend (no Docker)**

```bash
cd backend && python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt requirements-ml.txt
cp .env.example .env   # then set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL for fact-checking
cd .. && ./scripts/run_backend.sh
```

**(c) Extension load**

- Chrome/Brave/Edge: `chrome://extensions` → Developer mode → **Load unpacked** → select the repo's `extension` folder. Pin DoomFilter to the toolbar.
- Firefox: `about:debugging#/runtime/this-firefox` → **Load Temporary Add-on** → select `extension/manifest.json`.

**(d) Automated tests + evaluation ablation**

```bash
./scripts/package_extension.sh dev >/dev/null 2>&1 || true   # optional; only for the lint below
python backend/scripts/evaluate_benchmark.py   # deterministic offline ablation table, <2s, exit 0
ruff check backend/
python -m pytest backend/tests -q              # full offline suite (also passes transformers-blocked)
node --check extension/*.js
node backend/tests/hint_waterfall_harness.js
node backend/tests/popup_stream_harness.js
docker compose config --quiet
```

**8-minute live demo flow** (matches the Saturday presentation format: 8-minute demo + 2-minute Q&A):

| Time | On screen |
| --- | --- |
| 0:00-1:00 | The problem: a real TV anchor flagged 99% fake by a naive detector — compression and tickers fool single models |
| 1:00-2:30 | Architecture: dual-track fusion that never dilutes, provenance scanner, browser-first fact-check engine (flow chart above) |
| 2:30-4:00 | Live deepfake scan of a known face-swap (`EmXDVPaS-PQ`) → **94.1% DEEPFAKE_DETECTED** with per-module trace |
| 4:00-5:30 | Same scanner on a real broadcast clip → **13.1-38.9% AUTHENTIC**; single-model spike explained by the trace |
| 5:30-7:00 | Fact-check scan: browser captions in <500ms, claims verified against live sources, checkpoints arm on the timeline |
| 7:00-8:00 | The ablation table (100% vs 40% accuracy, 0% vs 80% FPR), Docker one-command reproducibility, test suite green |

## Tests, lint, and releasing

```bash
ruff check backend/
python -m pytest backend/tests -q
npx --yes web-ext lint --source-dir=extension --warnings-as-errors
./scripts/package_extension.sh v1.0.0
```

The packaging script writes a deterministic `dist/` plus `SHA256SUMS.txt`, both git-ignored. Cutting a release is a tag push, which publishes the extension binaries to a GitHub Release and the backend image to GHCR:

```bash
git tag v1.0.0
git push origin v1.0.0
```

The sticker badges in the overlay are bundled PNGs in `extension/assets/stickers/`, loaded through `extension/stickers.js` with inline SVG fallbacks from the same catalog. The overlay never uses `innerHTML` for dynamic content. Dropping replacement PNGs with the same filenames into that folder swaps the art with no code change.

## Contributors

- dishudhalwal12, creator and maintainer: backend pipeline, extension, packaging, and releases.
- Pulkit Khowal ([@Vishi2006](https://github.com/Vishi2006)), deepfake pipeline, parallel execution, and the text and image endpoints (PR #1).
- Divyanshu Saini, initial commit author.

Full details are in [CONTRIBUTORS.md](CONTRIBUTORS.md). The project is MIT licensed, see [LICENSE](LICENSE).
