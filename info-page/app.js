/* ==========================================================================
   DoomCheck static showcase — app.js
   Zero build step. Edit METRICS_CONFIG below to update every evaluation
   number, benchmark label and placeholder link across the site.
   ========================================================================== */

const METRICS_CONFIG = {
  benchmark: {
    // Logged in backend/benchmark_results/metrics_summary.json
    dataset: "Hemg/deepfake-and-real-images",
    split: "local balanced subset",
    scorer: "Offline score_face_image — 0.65 Wvolf ViT + 0.35 FFT",
    generatedAt: "2026-12-16T09:46:24+00:00",
    numReal: 20,
    numFake: 20,
    threshold: 0.5,
    accuracy: 0.8,
    precision: 0.7143,
    recall: 1.0,
    f1Score: 0.8333,
    rocAuc: 0.985,
    latencyMs: { mean: 43.38, median: 43.11, p95: 46.17, min: 41.99, max: 47.74 },
    confusionMatrix: { tn: 12, fp: 8, fn: 0, tp: 20 },
    scorerNote: "The live /analyze-deepfake verdict uses FF++/raiw tier rules and is not directly comparable to this offline scorer.",
    // [UPDATE FROM EVAL CSV] Social-platform benchmark has not been logged yet.
    liveSocialBenchmark: {
      status: "pending", // change to "logged" and fill summary after running the social-clip eval
      label: "Balanced real vs. manipulated clips across YouTube, X and Instagram",
      summary: ""
    }
  },
  links: {
    github: "https://github.com/dishudhalwal12/doomCheck",
    eventSite: "https://doomsnight.gdgnsec.xyz/",
    zynvo: "https://www.zynvosocial.com/events/78f6739f-9f10-4fc1-bd5a-1b4a987f1cad",
    demoVideo: "#demo-video", // replace with the published demo video URL
    deck: "#ppt-deck" // replace with the published presentation deck URL
  },
  screenshots: {
    // Drop assets/screenshot-fake.png, screenshot-real.png and screenshot-factcheck.png,
    // then flip enabled to true. While false, no image requests are made and the
    // built-in UI mockups stay in place (zero 404s, zero broken assets).
    enabled: false,
    fake: "assets/screenshot-fake.png",
    real: "assets/screenshot-real.png",
    factcheck: "assets/screenshot-factcheck.png"
  }
};

(function () {
  "use strict";

  const FX_STORAGE_KEY = "doomcheck-fx";
  const MAJOR_SLIDES = new Set([0, 3, 5, 7, 11]); // title, solution, approach, results, links
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  let fxEnabled = !motionQuery.matches;
  let sessionFxOverride = false;
  let storm = null;
  let shakeTimer = 0;
  let activeSlide = -1;
  let lastStrikeAt = 0;
  let slides = [];

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  const isNum = (value) => typeof value === "number" && Number.isFinite(value);
  const pad2 = (value) => String(value).padStart(2, "0");
  const clamp01 = (value) => Math.max(0, Math.min(1, value));
  const rand = (min, max) => min + Math.random() * (max - min);

  function pct(value, digits) {
    return isNum(value) ? (value * 100).toFixed(digits == null ? 1 : digits) + "%" : "—";
  }

  function dec(value, digits) {
    return isNum(value) ? value.toFixed(digits == null ? 3 : digits) : "—";
  }

  function ms(value) {
    return isNum(value) ? value.toFixed(2) + " ms" : "—";
  }

  function setTextAll(selector, text) {
    $$(selector).forEach((el) => {
      el.textContent = text;
    });
  }

  /* ------------------------------------------------------------------------
     1. Evaluation numbers (single source: METRICS_CONFIG)
     ------------------------------------------------------------------------ */

  function renderMetrics() {
    const b = METRICS_CONFIG.benchmark || {};
    const cm = b.confusionMatrix || {};
    const realTotal = isNum(cm.tn) && isNum(cm.fp) ? cm.tn + cm.fp : b.numReal;
    const fakeTotal = isNum(cm.fn) && isNum(cm.tp) ? cm.fn + cm.tp : b.numFake;
    const total = isNum(realTotal) && isNum(fakeTotal) ? realTotal + fakeTotal : null;

    const metricText = {
      accuracyPct: pct(b.accuracy, 1),
      accuracyRaw: dec(b.accuracy, 3),
      precisionPct: pct(b.precision, 1),
      precisionRaw: dec(b.precision, 4),
      recallPct: pct(b.recall, 1),
      recallRaw: dec(b.recall, 3),
      f1Pct: pct(b.f1Score, 1),
      f1Raw: dec(b.f1Score, 4),
      rocAuc: dec(b.rocAuc, 3),
      latencyMean: ms(b.latencyMs && b.latencyMs.mean),
      latencyMedian: ms(b.latencyMs && b.latencyMs.median),
      latencyP95: ms(b.latencyMs && b.latencyMs.p95),
      numReal: isNum(realTotal) ? String(realTotal) : "—",
      numFake: isNum(fakeTotal) ? String(fakeTotal) : "—",
      total: isNum(total) ? String(total) : "—",
      threshold: isNum(b.threshold) ? b.threshold.toFixed(2) : "—",
      generatedAt: b.generatedAt ? String(b.generatedAt).slice(0, 10) : "—",
      tn: isNum(cm.tn) ? String(cm.tn) : "—",
      fp: isNum(cm.fp) ? String(cm.fp) : "—",
      fn: isNum(cm.fn) ? String(cm.fn) : "—",
      tp: isNum(cm.tp) ? String(cm.tp) : "—"
    };

    $$("[data-metric]").forEach((el) => {
      const key = el.dataset.metric;
      if (Object.prototype.hasOwnProperty.call(metricText, key)) {
        el.textContent = metricText[key];
      }
    });

    $$("[data-bench]").forEach((el) => {
      const key = el.dataset.bench;
      if (key === "dataset") el.textContent = b.dataset || "—";
      if (key === "split") el.textContent = b.split || "—";
    });

    const meterValues = {
      accuracy: b.accuracy,
      precision: b.precision,
      recall: b.recall,
      f1: b.f1Score
    };

    window.requestAnimationFrame(() => {
      $$("[data-meter]").forEach((el) => {
        const value = meterValues[el.dataset.meter];
        if (isNum(value)) {
          el.style.width = (clamp01(value) * 100).toFixed(1) + "%";
        }
      });
    });

    $$("[data-cm]").forEach((el) => {
      const key = el.dataset.cm;
      el.textContent = isNum(cm[key]) ? String(cm[key]) : "—";
    });

    const summary = $("#matrixSummary");
    if (summary) {
      if (isNum(cm.tp) && isNum(cm.tn) && isNum(cm.fp) && isNum(cm.fn) && isNum(realTotal) && isNum(fakeTotal)) {
        const falseAlarms = cm.fp === 1 ? "false alarm" : "false alarms";
        summary.textContent =
          cm.tp + " of " + fakeTotal + " fakes caught; " +
          cm.tn + " of " + realTotal + " reals passed; " +
          cm.fp + " " + falseAlarms + ".";
      } else {
        summary.textContent = "Confusion-matrix cells are not populated in METRICS_CONFIG yet.";
      }
    }

    const live = b.liveSocialBenchmark || {};
    const pending = live.status !== "logged" || !live.summary;
    $$("[data-live-badge]").forEach((badge) => {
      badge.textContent = pending ? "Pending" : "Logged";
      badge.classList.toggle("panel-badge--green", !pending);
      badge.classList.toggle("panel-badge--pending", pending);
    });
    const liveSummary = $("#liveSocialSummary");
    if (liveSummary) {
      liveSummary.textContent = pending
        ? "No live social-platform benchmark (YouTube / X / Instagram) is logged in the repository yet. Add it under METRICS_CONFIG.benchmark.liveSocialBenchmark in app.js; this note and the KPI cards are driven by that single object."
        : live.summary;
    }
    const pendingTag = $(".pending-note .status-pending");
    if (pendingTag) pendingTag.textContent = pending ? "[UPDATE FROM EVAL CSV]" : "LOGGED";
  }

  /* ------------------------------------------------------------------------
     2. Link cards (all URLs come from METRICS_CONFIG.links)
     ------------------------------------------------------------------------ */

  function displayUrl(raw) {
    try {
      const parsed = new URL(raw, window.location.href);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return raw;
      const host = parsed.hostname.replace(/^www\./, "");
      const path = parsed.pathname.replace(/\/$/, "");
      return host + path;
    } catch (error) {
      return raw;
    }
  }

  function hydrateLinks() {
    const links = METRICS_CONFIG.links || {};
    const notice = $("#linkNotice");
    let noticeTimer = 0;

    function showNotice(message) {
      if (!notice) return;
      notice.textContent = message;
      window.clearTimeout(noticeTimer);
      noticeTimer = window.setTimeout(() => {
        if (notice.textContent === message) notice.textContent = "";
      }, 8000);
    }

    $$("[data-link-key]").forEach((card) => {
      const key = card.dataset.linkKey;
      const fallbackHref = card.getAttribute("href") || "";
      const raw = links[key] || fallbackHref;
      const pending = !raw || /^#/.test(String(raw));
      const badge = $("[data-link-badge]", card);
      const urlEl = $("[data-link-url]", card);

      card.classList.toggle("is-pending", pending);

      if (pending) {
        card.setAttribute("href", key === "demoVideo" ? "#demo-video" : key === "deck" ? "#ppt-deck" : "#" + key);
        card.removeAttribute("target");
        card.removeAttribute("rel");
        if (badge) badge.textContent = "Link pending";
        if (urlEl) {
          urlEl.textContent = key === "demoVideo"
            ? "Demo video URL not published yet"
            : key === "deck"
              ? "Presentation deck URL not published yet"
              : "Link not published yet";
        }
        card.addEventListener("click", (event) => {
          event.preventDefault();
          showNotice(
            key === "demoVideo"
              ? "Demo video is not linked yet. Add its URL to METRICS_CONFIG.links.demoVideo at the top of app.js."
              : key === "deck"
                ? "Presentation deck is not linked yet. Add its URL to METRICS_CONFIG.links.deck at the top of app.js."
                : "This link is not published yet. Add its URL to METRICS_CONFIG.links." + key + " at the top of app.js."
          );
        });
      } else {
        card.setAttribute("href", raw);
        card.setAttribute("target", "_blank");
        card.setAttribute("rel", "noopener noreferrer");
        if (badge) badge.textContent = "Open";
        if (urlEl) urlEl.textContent = displayUrl(raw);
        card.addEventListener("click", () => {
          if (notice && notice.textContent) notice.textContent = "";
        });
      }
    });
  }

  /* ------------------------------------------------------------------------
     3. Interactive architecture flowchart
     ------------------------------------------------------------------------ */

  const FLOW_NODES = {
    capture: {
      kicker: "Input · browser capture",
      title: "Browser Frame & Text Capture",
      model: "content.js · popup.js · transcript layer",
      badge: "On device / live",
      body: "The popup asks the content script for frames from the largest visible <video>. Untainted canvases capture up to 4 frames spaced 0.8 s apart (1 when paused) at ≤1280×720 JPEG 0.92; a tainted canvas falls back to captureVisibleTab (JPEG 0.82) cropped to the player rect. For fact-checks, transcripts come from youtube-transcript-api, signed timedtext, extension captions or faster-whisper base.",
      sees: "Browser-rendered video frames, page metadata (platform, verified account, author), and captions or audio transcript.",
      rule: "Deepfake requests go to POST /analyze-deepfake with video_frames; fact-check requests go to POST /analyze or /analyze/stream. URL-only scans fall back to yt-dlp + ffmpeg sampling up to 3 × 4 s windows.",
      path: "extension/content.js → captureVideoFrames; extension/popup.js → captureFramesViaTab; backend/main.py endpoints.",
      note: "Up to 8 frames accepted by the API, each ≤500 KB decoded. Frames supplied but all invalid return an honest FAILED; they never silently fall back to downloading the URL."
    },
    faceswap: {
      kicker: "Branch 01 · Face-swap specialist",
      title: "Face-Swap Specialist",
      model: "Xicor9/efficientnet-b0-ffpp-c23",
      badge: "PyTorch CPU",
      body: "EfficientNet-B0 fine-tuned on FaceForensics++ C23 scores each sharp face crop; the median across crops drives the face-swap signal. It never sees full frames or text.",
      sees: "1.3× padded 224×224 RGB face crops from MediaPipe/OpenCV boxes, rejected if narrower than 100 px or Laplacian variance <60. Needs at least 2 sharp crops for consensus.",
      rule: "Median ≥ 0.78 across ≥2 sharp crops → DEEPFAKE_DETECTED. Median 0.55–0.77 → SUSPICIOUS_MANIPULATION. Otherwise no face-swap signal.",
      path: "deepfake_service.py → _ffpp_face_crop, _ffpp_fake_probabilities, _local_deepfake_verdict.",
      note: "Fail-soft: missing weights leave the signal null instead of guessing. The FF++ gate requires at least 2 sharp faces, so a busy or multi-window scan still needs repeated evidence."
    },
    aigen: {
      kicker: "Branch 02 · AI-generated frame specialist",
      title: "AI-Generated Frame Specialist",
      model: "wiltodelta/raiw-source-classify (ONNX · multi-provider-source-v12)",
      badge: "ONNX Runtime · CPU",
      body: "The raiw ONNX classifier runs on every decoded full frame at native resolution — no face required — returning a synthetic probability, a yes/no synthetic flag and a guessed generator/source family.",
      sees: "Full frames at native resolution. For POST /analyze-image it also runs on a standalone image, with face-swap left null.",
      rule: "Video: ≥2 frames flagged at synthetic probability ≥0.80 (or synthetic flag) → DEEPFAKE_DETECTED. One AI hit or any synthetic flag → SUSPICIOUS_MANIPULATION. Standalone image: synthetic flag + probability ≥0.80 → DEEPFAKE_DETECTED.",
      path: "deepfake_service.py → _raiw_classify_frames, _summarize_raiw_results, _local_deepfake_verdict.",
      note: "The headline score is max(FF++ median, raiw median). When a model is absent its signal stays null — precision is never fabricated."
    },
    panels: {
      kicker: "Branch 03 · Split-screen & audio forensics",
      title: "Split-Screen & Audio Forensics",
      model: "OpenCV Canny/contour · MediaPipe lip-sync · MelodyMachine V2",
      badge: "Supporting / standalone",
      body: "Three supporting tools live beside the two main specialists: a Canny/contour panel detector for collage frames, optional MediaPipe mouth-aspect-ratio lip-sync against speech energy, and a standalone MelodyMachine audio classifier for voice-clone clips.",
      sees: "Panels: rectangular crops covering 12–85% of frame area with pixel std >25. Lip-sync: mouth landmarks + speech energy (needs ≥5 usable samples, off by default). Audio endpoint: ≤10 s of 16 kHz mono audio.",
      rule: "extract_panels is implemented in the service but is not wired into the current verdict gate. Lip-sync can raise a softer checkpoint only when DEEPFAKE_LIP_SYNC_ENABLED=true. /analyze-audio returns AUTHENTIC, SUSPICIOUS_MANIPULATION or VOICE_CLONE_DETECTED from the audio model.",
      path: "deepfake_service.py → extract_panels, _lip_sync_metrics; main.py → POST /analyze-audio → analyze_audio_bytes.",
      note: "Honest scope: split-panel extraction is a helper awaiting integration; voice-clone detection is a separate endpoint, not part of the video scan."
    },
    fact: {
      kicker: "Branch 04 · Misinformation & claim grounding",
      title: "Misinformation & Claim Grounding",
      model: "LLM claim windows + ddgs / Google News / Wikipedia",
      badge: "Live · no cache",
      body: "Transcript windows become checkable claims. Phase 1 uses an OpenAI-compatible LLM on overlapping 90-second windows (15 s overlap) to extract 3–5 anchored claims with a neutral primary query and a separate counterevidence query. Phase 2 runs live primary + counterevidence searches and asks the LLM for a source-indexed verdict using only the returned snippets.",
      sees: "Timestamped transcript segments (youtube-transcript-api, signed timedtext, extension captions or faster-whisper base) and live search snippets from ddgs (brave/yahoo), Google News RSS and Wikipedia; optional Tavily when configured.",
      rule: "Verdict ∈ {VERIFIED, FALSE, MISLEADING, OUT_OF_CONTEXT}. Only claims with sufficient live evidence become triggers; a 12–20 s pacing filter (default 14 s) spaces checkpoints. Search snippets are treated as untrusted evidence.",
      path: "factcheck_service.py → make_transcript_windows, extract_claims, search_web, verify_claim; transcript_service.py; main.py → /analyze, /analyze/stream, /analyze-text.",
      note: "Every scan is fresh with no cache. A scan can arm fewer checkpoints than claims spoken if live evidence is insufficient."
    },
    fusion: {
      kicker: "Decision layer · local forensics + fact-check gate",
      title: "Low-FPR Calibrated Fusion & 3-Tier Verdict",
      model: "FF++ + raiw tier rules in deepfake_service.py",
      badge: "Abstention-friendly",
      body: "Deepfake detection is rule-based fusion of the two main specialists, not a learned meta-classifier. Fact-checking stays independent and returns its own four verdicts; the interface composes them into one three-tier presentation.",
      sees: "Deepfake: FF++ median + sharp-face count, raiw median/hits/synthetic flag, optional FFT and lip-sync status. Fact-check: claimed-vs-found comparison against supplied primary and counterevidence snippets.",
      rule: "DEEPFAKE_DETECTED: FF++ median ≥0.78 across ≥2 sharp faces OR raiw ≥2 AI hits at ≥0.80. SUSPICIOUS_MANIPULATION: FF++ 0.55–0.77 or one AI hit/any synthetic flag. AUTHENTIC: none. NO_FACE_DETECTED / UNKNOWN / FAILED are reported honestly and map to Inconclusive — Verify with Fact-Checker in the UI.",
      path: "deepfake_service.py → _local_deepfake_verdict, build_deepfake_trigger, _ensemble_verdict_with_note (ViT helper guardrail); factcheck_service.py → verify_claim, extract_claims.",
      note: "The ViT helper path additionally requires Wvolf+SigLIP2 or visual+FFT consensus before arming a checkpoint; it is separate from the live FF++/raiw verdict. The offline benchmark scorer (0.65 Wvolf ViT + 0.35 FFT) on Slide 08 is reported for transparency and is not directly comparable."
    }
  };

  function initFlowchart() {
    const buttons = $$(".flow-node[data-node]");
    if (!buttons.length) return;

    function selectNode(key) {
      const data = FLOW_NODES[key];
      if (!data) return;
      buttons.forEach((btn) => {
        const active = btn.dataset.node === key;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
      const mapping = {
        flowDetailKicker: data.kicker,
        flowDetailTitle: data.title,
        flowDetailModel: data.model,
        flowDetailBadge: data.badge,
        flowDetailBody: data.body,
        flowDetailSees: data.sees,
        flowDetailRule: data.rule,
        flowDetailPath: data.path,
        flowDetailNote: data.note
      };
      Object.keys(mapping).forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.textContent = mapping[id];
      });
    }

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => selectNode(btn.dataset.node));
    });

    selectNode("faceswap");
  }

  /* ------------------------------------------------------------------------
     4. Showcase gallery — real PNGs replace fallback mockups automatically
     ------------------------------------------------------------------------ */

  function initGallery() {
    const shots = METRICS_CONFIG.screenshots || {};
    $$(".shot-img").forEach((img) => {
      const frame = img.closest(".shot-frame");
      if (!frame) return;
      const key = img.dataset.shot;
      const src = shots.enabled ? shots[key] : "";

      const showImage = () => {
        frame.classList.add("has-image");
        img.classList.add("is-loaded");
        img.style.display = "";
      };
      const showFallback = () => {
        frame.classList.remove("has-image");
        img.classList.remove("is-loaded");
        img.style.display = "none";
      };

      if (!shots.enabled || !src) {
        showFallback();
        return;
      }

      img.addEventListener("load", () => {
        if (img.naturalWidth > 0) showImage();
        else showFallback();
      });
      img.addEventListener("error", showFallback);
      img.src = src;
    });
  }

  /* ------------------------------------------------------------------------
     5. Scroll reveal
     ------------------------------------------------------------------------ */

  function initReveals() {
    const revealEls = $$(".reveal");
    if (!revealEls.length) return;

    if (!motionQuery.matches && "IntersectionObserver" in window) {
      const observer = new IntersectionObserver((entries, obs) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-revealed");
          obs.unobserve(entry.target);
        });
      }, { rootMargin: "0px 0px -7% 0px", threshold: 0.06 });

      revealEls.forEach((el) => observer.observe(el));
    } else {
      revealEls.forEach((el) => el.classList.add("is-revealed"));
    }
  }

  /* ------------------------------------------------------------------------
     6. Storm canvas — procedural emerald lightning, flash, screen-shake
     ------------------------------------------------------------------------ */

  function shakeScreen(duration) {
    if (!fxEnabled || motionQuery.matches) return;
    const hosts = [$("#topbar"), $("#deck")].filter(Boolean);
    if (!hosts.length) return;
    window.clearTimeout(shakeTimer);
    hosts.forEach((el) => {
      el.classList.remove("doom-shake");
      void el.offsetWidth;
      el.classList.add("doom-shake");
    });
    shakeTimer = window.setTimeout(() => {
      hosts.forEach((el) => el.classList.remove("doom-shake"));
    }, (duration || 440) + 50);
  }

  function clearShake() {
    window.clearTimeout(shakeTimer);
    [$("#topbar"), $("#deck")].forEach((el) => {
      if (el) el.classList.remove("doom-shake");
    });
  }

  function createStorm(canvas) {
    const noopStorm = {
      start() {},
      stop() {},
      resize() {},
      strike() {},
      isRunning() { return false; }
    };
    if (!canvas) return noopStorm;
    const ctx = canvas.getContext("2d", { alpha: true, desynchronized: true });
    if (!ctx) return noopStorm;

    const state = {
      width: 0,
      height: 0,
      dpr: 1,
      running: false,
      raf: 0,
      lastTs: 0,
      nextAmbient: 0,
      bolts: [],
      flash: 0,
      hadContent: false,
      enabled: false
    };

    function resize() {
      const w = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1);
      const h = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 1);
      const dpr = Math.min(window.devicePixelRatio || 1, window.innerWidth < 700 ? 1.5 : 2);
      state.width = w;
      state.height = h;
      state.dpr = dpr;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = w + "px";
      canvas.style.height = h + "px";
      state.bolts = [];
      state.flash = 0;
      state.hadContent = false;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
    }

    function jagged(x1, y1, x2, y2, offset, iterations) {
      let points = [{ x: x1, y: y1 }, { x: x2, y: y2 }];
      let displacement = offset;
      for (let it = 0; it < iterations; it++) {
        const next = [];
        for (let i = 0; i < points.length - 1; i++) {
          const a = points[i];
          const b = points[i + 1];
          next.push(a);
          next.push({
            x: (a.x + b.x) / 2 + rand(-displacement, displacement),
            y: (a.y + b.y) / 2 + rand(-displacement, displacement) * 0.35
          });
        }
        next.push(points[points.length - 1]);
        points = next;
        displacement *= 0.55;
      }
      return points;
    }

    function clampNum(value, min, max) {
      return Math.max(min, Math.min(max, value));
    }

    function makeBolt(strength, index, count) {
      const w = state.width;
      const h = state.height;
      // Evenly distribute bolts across the full viewport width so a strike
      // reaches everywhere instead of clustering on one side.
      const slot = (index + 0.5 + rand(-0.24, 0.24)) / Math.max(1, count);
      const startX = clampNum(slot * w, w * 0.035, w * 0.965);
      const startY = -rand(12, Math.max(24, h * 0.07));
      const endX = clampNum(startX + rand(-w * 0.27, w * 0.27), w * 0.025, w * 0.975);
      const endY = rand(h * 0.76, h * 1.06);
      const mainOffset = Math.max(28, w * 0.044 + h * 0.029) * strength;
      const mainPts = jagged(startX, startY, endX, endY, mainOffset, 6);
      const paths = [{
        pts: mainPts,
        width: Math.max(1.7, (1.9 + Math.random() * 1.2) * strength),
        alpha: 1
      }];

      // Multiple long forks across the page
      const branchCount = 2 + Math.floor(Math.random() * 3);
      for (let b = 0; b < branchCount; b++) {
        const idx = Math.floor(rand(mainPts.length * 0.1, mainPts.length * 0.74));
        const anchor = mainPts[Math.min(mainPts.length - 2, Math.max(1, idx))];
        const direction = Math.random() < 0.5 ? -1 : 1;
        const branchEndX = clampNum(anchor.x + direction * rand(w * 0.14, w * 0.36), -w * 0.02, w * 1.02);
        const branchEndY = clampNum(anchor.y + rand(-h * 0.12, h * 0.38), 0, h * 1.05);
        const branchPts = jagged(
          anchor.x,
          anchor.y,
          branchEndX,
          branchEndY,
          Math.max(16, w * 0.028 + h * 0.018) * strength,
          4
        );
        paths.push({
          pts: branchPts,
          width: Math.max(0.75, (0.82 + Math.random() * 0.68) * strength),
          alpha: rand(0.52, 0.9)
        });
      }

      state.bolts.push({
        paths: paths,
        life: 0,
        maxLife: rand(1.0, 1.85),
        strength: strength
      });
    }

    function strike(options) {
      if (!state.enabled || !state.running) return;
      const opts = options || {};
      const intensity = isNum(opts.intensity) ? opts.intensity : 1;
      const count = Math.max(1, Math.min(8, opts.bolts || 1));
      for (let i = 0; i < count; i++) {
        makeBolt(intensity * (i === 0 ? 1 : rand(0.78, 1.02)), i, count);
      }
      state.flash = Math.max(state.flash, isNum(opts.flash) ? opts.flash : 0.52);
      if (opts.shake) shakeScreen(opts.shake);
    }

    function ambientStrike() {
      if (document.hidden) return;
      strike({
        intensity: rand(0.86, 1.2),
        bolts: Math.random() < 0.5 ? 3 : 2,
        flash: rand(0.3, 0.58),
        shake: Math.random() < 0.3 ? 180 : 0
      });
    }

    function render() {
      const w = state.width;
      const h = state.height;
      ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.globalCompositeOperation = "lighter";

      for (let bi = 0; bi < state.bolts.length; bi++) {
        const bolt = state.bolts[bi];
        const t = Math.min(1, bolt.life / bolt.maxLife);
        const envelope = Math.pow(1 - t, 1.12) * (0.7 + Math.random() * 0.3);
        for (let pi = 0; pi < bolt.paths.length; pi++) {
          const path = bolt.paths[pi];
          const pts = path.pts;
          ctx.beginPath();
          ctx.moveTo(pts[0].x, pts[0].y);
          for (let i = 1; i < pts.length; i++) {
            ctx.lineTo(pts[i].x, pts[i].y);
          }
          ctx.lineJoin = "round";
          ctx.lineCap = "round";

          ctx.strokeStyle = "rgba(0, 255, 102, " + (0.1 * envelope * path.alpha).toFixed(3) + ")";
          ctx.lineWidth = path.width * 12;
          ctx.stroke();

          ctx.strokeStyle = "rgba(24, 224, 111, " + (0.38 * envelope * path.alpha).toFixed(3) + ")";
          ctx.lineWidth = path.width * 4.4;
          ctx.stroke();

          ctx.strokeStyle = "rgba(230, 255, 242, " + (0.96 * envelope * path.alpha).toFixed(3) + ")";
          ctx.lineWidth = Math.max(0.9, path.width * 1.05);
          ctx.stroke();
        }
      }

      if (state.flash > 0.003) {
        const gradient = ctx.createLinearGradient(0, 0, 0, h);
        gradient.addColorStop(0, "rgba(0, 255, 102, " + (state.flash * 0.125).toFixed(3) + ")");
        gradient.addColorStop(0.5, "rgba(0, 255, 102, " + (state.flash * 0.06).toFixed(3) + ")");
        gradient.addColorStop(1, "rgba(0, 255, 102, " + (state.flash * 0.02).toFixed(3) + ")");
        ctx.fillStyle = gradient;
        ctx.fillRect(0, 0, w, h);
      }
      ctx.globalCompositeOperation = "source-over";
    }

    function clearCanvas() {
      ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
      ctx.clearRect(0, 0, state.width, state.height);
    }

    function frame(ts) {
      if (!state.running) return;
      if (!state.lastTs) state.lastTs = ts;
      const dt = Math.min(0.06, (ts - state.lastTs) / 1000 || 0.016);
      state.lastTs = ts;

      for (let i = 0; i < state.bolts.length; i++) state.bolts[i].life += dt;
      state.bolts = state.bolts.filter((bolt) => bolt.life < bolt.maxLife);

      state.flash *= Math.exp(-dt * 4.1);
      if (state.flash < 0.003) state.flash = 0;

      const needsDraw = state.bolts.length > 0 || state.flash > 0.003;
      if (needsDraw) {
        render();
        state.hadContent = true;
      } else if (state.hadContent) {
        clearCanvas();
        state.hadContent = false;
      }

      if (ts >= state.nextAmbient) {
        ambientStrike();
        state.nextAmbient = ts + rand(2100, 4300);
      }

      state.raf = window.requestAnimationFrame(frame);
    }

    function start() {
      if (state.running) return;
      state.enabled = true;
      state.running = true;
      resize();
      state.lastTs = 0;
      state.nextAmbient = performance.now() + rand(900, 2200);
      state.raf = window.requestAnimationFrame(frame);
    }

    function stop() {
      state.enabled = false;
      state.running = false;
      if (state.raf) window.cancelAnimationFrame(state.raf);
      state.raf = 0;
      state.bolts = [];
      state.flash = 0;
      state.hadContent = false;
      clearCanvas();
    }

    window.addEventListener("resize", () => {
      if (!state.running) return;
      resize();
    }, { passive: true });

    document.addEventListener("visibilitychange", () => {
      if (!state.running) return;
      if (document.hidden) {
        if (state.raf) window.cancelAnimationFrame(state.raf);
        state.raf = 0;
      } else if (!state.raf) {
        state.lastTs = 0;
        state.nextAmbient = performance.now() + rand(1200, 2600);
        state.raf = window.requestAnimationFrame(frame);
      }
    });

    return {
      start: start,
      stop: stop,
      resize: resize,
      strike: strike,
      isRunning: function () { return state.running; }
    };
  }

  function syncFxState(options) {
    const opts = options || {};
    const toggle = $("#fxToggle");
    const label = $("#fxLabel");

    document.documentElement.dataset.fx = fxEnabled ? "on" : "off";
    if (toggle) {
      toggle.setAttribute("aria-pressed", fxEnabled ? "true" : "false");
      toggle.title = fxEnabled
        ? "Lightning, flash and screen-shake effects are on. Click to pause them."
        : "Effects are paused. Click to enable lightning, flash and screen-shake.";
    }
    if (label) label.textContent = fxEnabled ? "FX: ON" : "FX: OFF";

    if (fxEnabled) {
      if (!storm) storm = createStorm($("#storm"));
      if (storm) storm.start();
      if (opts.celebrate && storm) {
        storm.strike({ intensity: 1.28, bolts: 4, flash: 0.78, shake: 340 });
      }
    } else {
      if (storm) storm.stop();
      clearShake();
      $$(".impact").forEach((el) => el.classList.remove("impact"));
    }
  }

  function initFx() {
    const toggle = $("#fxToggle");
    if (!toggle) return;

    fxEnabled = !motionQuery.matches;
    try {
      const stored = window.localStorage.getItem(FX_STORAGE_KEY);
      if (!motionQuery.matches && stored === "off") fxEnabled = false;
      if (!motionQuery.matches && stored === "on") fxEnabled = true;
    } catch (error) {
      /* storage unavailable — use motion preference only */
    }

    storm = createStorm($("#storm"));
    syncFxState({ celebrate: false });

    toggle.addEventListener("click", () => {
      sessionFxOverride = true;
      fxEnabled = !fxEnabled;
      try {
        window.localStorage.setItem(FX_STORAGE_KEY, fxEnabled ? "on" : "off");
      } catch (error) {
        /* ignore storage errors */
      }
      syncFxState({ celebrate: true });
    });

    if (typeof motionQuery.addEventListener === "function") {
      motionQuery.addEventListener("change", (event) => {
        if (sessionFxOverride) return;
        fxEnabled = !event.matches;
        syncFxState({ celebrate: false });
      });
    }

    // Hero entrance strike — one orchestrated lightning moment.
    window.setTimeout(() => {
      if (fxEnabled && storm) {
        storm.strike({ intensity: 1.55, bolts: 6, flash: 1.0, shake: 640 });
      }
    }, 420);
  }

  function fireStrike(options) {
    if (!fxEnabled || !storm) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    storm.strike(options);
  }

  /* ------------------------------------------------------------------------
     7. Slide navigation, progress rail, keyboard arrows
     ------------------------------------------------------------------------ */

  function updateActiveUI(index) {
    const slide = slides[index];
    if (!slide) return;
    const num = index + 1;
    const padded = pad2(num);
    const title = slide.dataset.title || "";

    $$(".rail-link").forEach((link) => {
      const active = Number(link.dataset.slide) === num;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });

    $$(".topnav-link").forEach((link) => {
      const active = Number(link.dataset.navSlide) === num;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });

    const activeNav = $(".topnav-link.is-active");
    const navWrap = activeNav && activeNav.parentElement;
    if (activeNav && navWrap && navWrap.scrollWidth > navWrap.clientWidth + 4) {
      const targetLeft = activeNav.offsetLeft - navWrap.clientWidth / 2 + activeNav.offsetWidth / 2;
      try {
        navWrap.scrollTo({
          left: Math.max(0, targetLeft),
          behavior: motionQuery.matches ? "auto" : "smooth"
        });
      } catch (error) {
        navWrap.scrollLeft = Math.max(0, targetLeft);
      }
    }

    const current = $("#topbarCurrent");
    if (current) current.textContent = padded + " / 12";

    const announcer = $("#slideAnnouncer");
    if (announcer) announcer.textContent = "Slide " + padded + " of 12: " + title;
  }

  function handleActiveSlide(nextIndex) {
    if (nextIndex === activeSlide) return;
    const previous = activeSlide;
    activeSlide = nextIndex;
    updateActiveUI(nextIndex);

    if (previous < 0 || !fxEnabled) return;

    const now = performance.now();
    if (now - lastStrikeAt < 1500) return;
    lastStrikeAt = now;

    if (MAJOR_SLIDES.has(nextIndex)) {
      fireStrike({ intensity: 1.34, bolts: 4, flash: 0.78, shake: 340 });
    } else {
      fireStrike({ intensity: 0.96, bolts: 2, flash: 0.44, shake: 150 });
    }
  }

  function updateFromScroll() {
    const scrollTop = window.scrollY || window.pageYOffset || 0;
    const docEl = document.documentElement;
    const maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
    const progress = clamp01(scrollTop / maxScroll);

    const progressBar = $("#topbarProgress");
    if (progressBar) progressBar.style.transform = "scaleX(" + progress.toFixed(4) + ")";

    const probeY = window.innerHeight * 0.37;
    let index = 0;
    for (let i = 0; i < slides.length; i++) {
      const rect = slides[i].getBoundingClientRect();
      if (rect.top <= probeY) index = i;
      else break;
    }
    handleActiveSlide(index);
  }

  function goToSlide(index) {
    if (!slides.length) return;
    const next = Math.max(0, Math.min(slides.length - 1, index));
    const behavior = motionQuery.matches ? "auto" : "smooth";
    slides[next].scrollIntoView({ behavior: behavior, block: "start" });
  }

  function initNavigation() {
    slides = $$(".slide");
    if (!slides.length) return;

    let ticking = false;
    function requestUpdate() {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(() => {
        ticking = false;
        updateFromScroll();
      });
    }

    window.addEventListener("scroll", requestUpdate, { passive: true });
    window.addEventListener("resize", requestUpdate, { passive: true });
    window.addEventListener("load", requestUpdate);
    requestUpdate();

    document.addEventListener("keydown", (event) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target;
      if (target && typeof target.closest === "function" &&
          target.closest("input, textarea, select, [contenteditable='true']")) {
        return;
      }

      let direction = 0;
      if (event.key === "ArrowDown" || event.key === "PageDown") direction = 1;
      else if (event.key === "ArrowUp" || event.key === "PageUp") direction = -1;
      else if (event.key === "Home") {
        event.preventDefault();
        goToSlide(0);
        return;
      } else if (event.key === "End") {
        event.preventDefault();
        goToSlide(slides.length - 1);
        return;
      }

      if (!direction) return;
      event.preventDefault();
      const current = activeSlide < 0 ? 0 : activeSlide;
      goToSlide(current + direction);
    });
  }

  /* ------------------------------------------------------------------------
     8. Impact micro-shake on CTAs / badges
     ------------------------------------------------------------------------ */

  function initImpactEffects() {
    $$("[data-impact]").forEach((el) => {
      let last = 0;
      const fire = () => {
        if (!fxEnabled || motionQuery.matches) return;
        const now = performance.now();
        if (now - last < 620) return;
        last = now;
        el.classList.remove("impact");
        void el.offsetWidth;
        el.classList.add("impact");
        window.setTimeout(() => el.classList.remove("impact"), 340);
      };
      el.addEventListener("pointerenter", fire);
      el.addEventListener("click", fire);
    });
  }

  /* ------------------------------------------------------------------------
     Init
     ------------------------------------------------------------------------ */

  function init() {
    renderMetrics();
    hydrateLinks();
    initFlowchart();
    initGallery();
    initReveals();
    initFx();
    initNavigation();
    initImpactEffects();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
