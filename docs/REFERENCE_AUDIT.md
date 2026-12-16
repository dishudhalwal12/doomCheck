# DoomFilter — `live-fact-checker` reference audit

Date: 2026-12-16 (session clock) · Reference: `https://github.com/alandaitch/live-fact-checker.git`
cloned **outside** this project to `~/Downloads/live-fact-checker` (read-only; commit
`15fe9b4a6d405d9c16db83cd4e17b7e3885f3605`, “Initial release v2.0.0”). No reference files were
copied into DoomFilter’s git history or tree; only patterns were adapted.

Files inspected: `manifest.json`, `background.js`, `content.js`, `sidepanel.js`,
`sidepanel.html` (skim), `whisper-sandbox.html`, `README.md`.

DoomFilter’s signature V1 surface was preserved throughout: popup → backend scan, YouTube /
X / Instagram `<video>` support, auto-pause in a 1.5s window after a flagged line ends
(12–20s pacing), frosted dark-glass on-video overlay with SVG stickers and clickable
sources, `speechSynthesis` readout, SQLite cache-first, and
`deepfake_status: "PENDING_V2"`. No side panel was added.

---

## Top 5 patterns worth adopting (and where they landed)

### 1. Signed timedtext extraction from the freshest player response — `background.js`

Reference (`GET_FULL_TRANSCRIPT`, MAIN world): take `movie_player.getPlayerResponse()`
first (fresh valid signed URLs), fall back to `ytInitialPlayerResponse`; preserve the
signed `baseUrl` exactly and only append `fmt=json3` when `fmt=` is absent; parse JSON3
events (`tStartMs`/`dDurationMs`/`segs[].utf8`) or XML `<p>/<text>` timings; retry once if
the body is empty.

Adopted, with two necessary deviations found by live testing:

| DoomFilter change | Location |
| --- | --- |
| Backend `_fetch_youtube_timedtext`: Innertube (ANDROID) tracks → WEB player tracks → timedtext list; per-track URL variants (as-is, then `fmt=json3`); JSON3 + SRV3/XML parsers with ms timing | `backend/transcript_service.py` |
| Extension MAIN-world `extractYouTubeTimedtextInPage` with the same track preference, sent to the backend as a trusted `youtube-timedtext` hint | `extension/popup.js` |
| Optional `transcript_segments` / `transcript_source` on `POST /analyze`; trusted hints are tried before Whisper, live-caption hints only after all backend paths fail | `backend/main.py`, `sanitize_transcript_segments` |

Deviations (both verified live, see “Live findings”): WEB watch-page tracks are currently
`exp=xpe` PoToken-bound and fetch as empty bodies from both Python and the browser, so the
ANDROID Innertube player context (the same trick `youtube-transcript-api` uses) is tried
first. YouTube’s Trusted Types policy blocks `DOMParser` in MAIN world, so the page
extractor prefers JSON3 and falls back to a regex SRV3 decoder instead of the reference’s
`DOMParser` XML branch.

### 2. Hybrid live-caption capture — `content.js`

Reference: poll captions every 500ms; require 2 stable polls before sending
(pre-recorded debounce); accumulate the longest text in a window and flush it after
3.5s of continuous change or every 4s (live streams); strip already-sent overlap by
prefix/suffix matching against a short history; filter YouTube settings-menu junk text.

Adopted passively in `extension/content.js` (`CAPTION_*`, `captureLiveCaption`,
`getLiveCaptionSegments`, `DOOMFILTER_GET_LIVE_CAPTIONS`):

- Same 500ms polling, stability threshold, longest-in-window flush, max-wait flush,
  overlap extraction, history dedupe, and junk-pattern filtering.
- Segments carry video-time `start`/`end` from the attached `<video>` and are capped
  (rolling 1,000) and reset on SPA navigation.
- Deliberate difference: DoomFilter never force-clicks the CC button (the reference
  does). Capture is passive — it only sees captions the viewer already enabled — and
  the backend uses these partial segments only as a last-resort fallback, after
  backend captions/timedtext and Whisper fail.

### 3. Two-phase batch analysis — `sidepanel.js: analyzeNow`

Reference: fetch full transcript → merge tiny segments into ~20s paragraphs → **Phase 1**
(0–40%): identify claims chunk-by-chunk (150 words/chunk) → **Phase 2** (40–100%):
verify each claim one by one, retrying the same chunk/claim on rate limits
(`i--` loop).

Adopted in `backend/factcheck_service.py`, keeping DoomFilter’s finer sentence chunks
because trigger times must be exact line ends:

- `group_transcript` (unchanged) → `make_transcript_windows`: overlapping time windows
  (default 90s, 15s overlap; `TRANSCRIPT_WINDOW_SEC`/`TRANSCRIPT_OVERLAP_SEC`),
  split by prompt size via `_split_batch_by_chars`. `_batch_chunks` remains as a
  compatible alias.
- Phase 1 now returns `assertion` (testable paraphrase), `specific_detail`, and a
  separate `counterevidence_query` per claim (old responses without them still parse).
- Overlap duplicates are deduped by `(chunk_id, assertion)` and `(claim, trigger_sec)`.
- Pacing filter unchanged (12–20s, default 14s), then Phase 2 runs as a queue
  (`_verify_claims_sequentially`) instead of the previous parallel search + loop.

Trade-off: overlapping windows cost more Phase-1 LLM calls (16 vs 3 char-batches for the
18-minute test lecture). Raise `TRANSCRIPT_WINDOW_SEC` or lower overlap for long videos
if cost/latency matters more than boundary context.

### 4. Sequential verification queue + adaptive rate-limit handling

Reference: a sliding-window budget tracker (`acquireSlot`, 14 RPM / 1400 RPD for Gemini
free tier), server `RetryInfo` backoff on 429, an adaptive interval that stretches when
the budget is tight, and a one-at-a-time verification queue that re-queues the same
claim after a rate-limit wait.

Adopted for DoomFilter’s provider-agnostic stack (the Gemini-specific RPM window was
**not** copied, because limits differ per OpenAI-compatible provider):

- Phase 2 is strictly sequential per claim: primary `ddgs` search → counterevidence
  search → LLM verdict (`_search_claim_evidence`, merged/deduped to ≤6 angle-tagged
  results). `_search_claims` is retained as the single-claim seam; `SEARCH_CONCURRENCY`
  is now legacy/helper-only.
- Adaptive pacing: `VERIFICATION_DELAY_SEC` (default 0.75s) between claims; on an LLM
  429 the same claim retries up to `VERIFICATION_MAX_RETRIES` (default 2) with
  exponential backoff `RATE_LIMIT_BASE_DELAY_SEC`→`RATE_LIMIT_MAX_DELAY_SEC`
  (defaults 5s→60s), and the inter-claim delay then decays back toward the base.
- Cost: scans are slower than the old parallel search (see Verification). That is the
  intended rate-limit safety trade.

### 5. Rigorous identification + verification prompts

Reference `identifyClaims` requires a concrete anchor (number/date/named event/
attribution, hedges included), a precise `summary`, and a data-finding `searchQuery`.
Reference `verifyClaim` forces searching for the specific data point, compares
claimed-vs-actual figures, marks sweeping narratives with no single data point
`UNCERTAIN`, and self-overrides `TRUE→UNCERTAIN` when its own explanation contradicts
the verdict.

Adopted in `CLAIM_EXTRACTION_SYSTEM` / `VERDICT_SYSTEM`, mapped to DoomFilter verdicts:

- Phase 1: no `specific_detail`, no claim. Sweeping claims are included only with a
  scoped assertion (period/population/event); undefined slogans are skipped.
  Approximate numbers stay checkable with hedges preserved.
- Phase 2: decide scope → claimed-vs-found data → actively weigh counterevidence →
  quote speaker/date/original-wording checks. Hierarchy: core false → `FALSE`; core
  true but material context missing → `OUT_OF_CONTEXT`; partly true but distorted →
  `MISLEADING`; `VERIFIED` only on direct support at the stated scope (never from
  absence of a debunk).
- Explanations must use claimed-vs-found form; new internal fields
  `counterevidence_assessment` and `confidence` are requested and enforced:
  confidence < 0.5 skips the trigger, and a `VERIFIED` verdict whose explanation
  reports contrary data is skipped (the DoomFilter equivalent of `TRUE→UNCERTAIN`).
  Because DoomFilter has no `UNCERTAIN` overlay verdict, insufficient/vague evidence
  produces **no trigger** rather than an uncertain card.

### Local Whisper fallback — pattern already present, kept server-side

Reference `whisper-sandbox.html` runs `@xenova/transformers` Whisper (tiny-en /
multilingual) in a CSP-relaxed sandbox page; `sidepanel.js` captures tab audio
(`getDisplayMedia`, 16kHz, 5s buffers) or mic speech and transcribes without
timestamps. DoomFilter already had the stronger equivalent — backend `yt-dlp`
audio download + `faster-whisper` (`base`, int8, VAD) **with timestamps**, which also
covers X/Instagram and needs no display-media permission or in-browser model download.
No browser Whisper was added; the reference’s “local Whisper when captions are
unavailable” role is filled by the existing backend chain (now: captions →
any-language tracks → signed timedtext → extension hint → Whisper).

### Intentionally not copied

Side-panel UI and inline transcript highlighting (conflicts with the overlay signature),
Gemini grounded search (spec requires OpenAI-compatible + `ddgs`), Gemini RPM constants,
HTML report export / i18n / clarification Q&A (out of V1 scope), force-enabling CC,
`DOMParser` XML parsing in MAIN world (Trusted Types), and browser Whisper sandboxing
(above).

---

## Live findings that shaped the adaptation

1. **WEB signed tracks fetch empty.** Both Python and in-page fetches of watch-page
   `baseUrl`s (all `exp=xpe`) returned HTTP 200 with 0 bytes. ANDROID Innertube tracks
   (no `exp=xpe`) fetch correctly: backend timedtext returned 6 segments for
   `jNQXAC9IVRw` and 286 for `aircAruvnKk`; the extension MAIN-world extractor captured
   the same 286 segments for `aircAruvnKk`.
2. **Trusted Types blocks `DOMParser` in MAIN world** (“requires TrustedHTML
   assignment”). Fixed by preferring JSON3 and decoding SRV3 with regex/entity
   decoding.
3. **Sequential Phase 2 is slower but steadier.** Full scan E2E (fake LLM + live DDGS):
   ~46s for 3 claims with 6 sequential searches + 3 verdicts, vs ~12s parallel before.
   No DDGS burst-429 skips occurred in the passing run.

## Verification (this upgrade)

- Unit/audit suite (`/tmp/df_audit_test.py`): timedtext JSON3/SRV3/XML parsers, track
  choice, signed-URL handling, hint sanitisation, fallback ordering
  (captions → any-language → timedtext → trusted hint → Whisper), overlapping windows,
  Phase-1 new fields + dedupe, sequential queue order with counterevidence merging,
  429 retry/backoff, verdict self-consistency guards, API hint paths — **all passed**.
- Live backend timedtext: `jNQXAC9IVRw` (6 segs) and `aircAruvnKk` (286 segs) OK;
  any-language caption fallback OK (6 segs).
- Browser E2E (Chromium, unpacked extension): MAIN-world timedtext capture (286 segs,
  full coverage), local hybrid live-caption capture (3 segments), demo overlay,
  popup URL/toggle/503 states, overlay state machine (scrub/fullscreen/SPA), and the
  full fake-LLM scan flow (status transitions → 3 armed checkpoints → pause/voice on
  all three, cached rescan in 45ms) — **all passed**.
- `web-ext lint`: 0 errors, 0 warnings. `node --check` and Python compile clean.

## Residual risks

- YouTube caption plumbing (Innertube contexts, PoToken, signed URLs) changes often;
  multiple independent paths are layered so one breakage degrades to the next, ending
  at Whisper.
- DDGS can still return zero results for a query after retries; that claim is skipped
  (primary + counterevidence merging makes a total miss less likely).
- Live-caption hints are partial by nature (only what played with CC on) and are used
  only after full-transcript paths fail.
- X/Instagram audio downloads may still need `YTDLP_COOKIES_FILE` for login-gated posts.
- Long-video Phase-1 cost scales with window count; tune `TRANSCRIPT_WINDOW_SEC`,
  `TRANSCRIPT_OVERLAP_SEC`, and `LLM_BATCH_MAX_CHARS` for your provider budget.
