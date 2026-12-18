# DoomCheck — standalone showcase site (`info-page/`)

100% static, zero-build presentation for **DoomCheck** by **Team Extension** (Divyanshu Saini & Pulkit Khowal) for **ML Sprint 2026: Doomsnight** (GDG on Campus NSEC, **Tier 3: Doom’s Protocol**).

## Files

```text
info-page/
├── index.html          # all 12 slides, semantic markup, inline SVG icons + Doom mask
├── styles.css          # Dr. Doom / Latverian Cyber-Arcane theme + responsive + reduced motion
├── app.js              # METRICS_CONFIG, lightning canvas, FX toggle, slide nav, flowchart, metrics
├── README.md           # this file
└── assets/
    ├── doom-logo.jpg     # recent Downloads image 2 — topbar/footer logo + favicon source
    ├── doom-landing.webp # recent Downloads image 1 — landing background (white removed)
    ├── favicon.png       # 64px favicon cropped from doom-logo.jpg
    ├── README.md         # screenshot drop instructions
    └── screenshot-*.png  # add these three optional real captures
```

The GitHub Pages deployment workflow for this folder lives at `.github/workflows/pages.yml`.

No core project files are imported or modified — this folder can be deployed on its own.

The hero uses the actual Doctor Doom artwork instead of the earlier inline SVG mask: image 1 (`download.jpg` from Downloads, most recent) sits behind the landing slide as a right-anchored background with its white background removed into a transparent WebP, and image 2 (`Doctor Doom trendy photo 👽⚡.jpg`, second most recent) replaces the generated logo crest in the top navbar, footer and favicon.

The `DoomCheck` wordmark is set in title case (Grenze Gotisch), filled toxic green with a white stroke, black offset layers and a continuous horror-style `title-flicker` animation. The animation pauses when **FX: OFF** is selected or `prefers-reduced-motion: reduce` is active. Slide 01’s tiny “advance slides / scroll to explore” strip and gallery developer hints were removed for a cleaner look. Slide 02 now contains only the two member names and colleges plus the full problem statement and DoomCheck solution overview (misinformation/live fact-checking + deepfake detection for video and images).

## Run locally

From the repository root (`D:\coding\doomCheck`):

```bash
# Python 3 (recommended, no installs)
python -m http.server 4173 --directory info-page
# Windows alternative if `python` is not on PATH:
py -m http.server 4173 --directory info-page
# then open http://localhost:4173/
```

Or, if you are already inside `info-page/`:

```bash
cd info-page
python -m http.server 4173
```

Other zero-config options:

```bash
npx serve info-page -l 4173     # Node.js alternative
```

You can also double-click `info-page/index.html` to open it directly with `file://` (Google Fonts fall back to system fonts when offline; screenshots with `screenshots.enabled: true` still load relative to the file). Using a local server is closer to how GitHub Pages/Vercel will serve it.

## Deploy

### GitHub Pages (this repository)

A ready workflow lives at `.github/workflows/pages.yml`. It uploads **only `info-page/`** as the Pages artifact and deploys it on every push to `main` that changes `info-page/`, or when run manually.

One-time setup on GitHub:

1. Push/merge `info-page/` and `.github/workflows/pages.yml` to the `main` branch.
2. Open the repository on GitHub → **Settings** → **Pages**.
3. Under **Build and deployment**, set **Source** to **GitHub Actions** (not “Deploy from a branch”).
4. Go to **Actions** → **Deploy info-page to GitHub Pages** → **Run workflow** (or push another change under `info-page/`).
5. The site publishes at:
   `https://dishudhalwal12.github.io/doomCheck/`

Why it works under the `/doomCheck/` subpath: every CSS, JS, favicon and screenshot reference is relative (`styles.css`, `app.js`, `assets/...`), there is no build step, no server-side routing, and no root-relative `/assets` link. The workflow is only compatible with **Source: GitHub Actions**; “Deploy from a branch” can only serve `/` or `/docs`, not a custom `/info-page` folder.

### Vercel
1. Import `dishudhalwal12/doomCheck` (or push this folder to its own repo).
2. Set **Root Directory** to `info-page`.
3. Framework Preset: **Other**. Build Command: leave empty. Output Directory: `.`.
4. Deploy. `index.html` is served at the root.

### Netlify
- Drag the `info-page` folder onto Netlify Drop, or set Base directory to `info-page`, Build command empty, Publish directory `info-page`.

## Update in 10 seconds

Open `app.js` and edit only the `METRICS_CONFIG` object at the very top.

- **KPI cards, confusion matrix, latency strip, generated date, dataset label, sample counts, threshold:** update `benchmark.*` and `benchmark.confusionMatrix`.
- **Social-platform benchmark:** change `liveSocialBenchmark.status` to `"logged"` and put a short text summary in `liveSocialBenchmark.summary`. The visible `[UPDATE FROM EVAL CSV]` tag switches to `LOGGED`.
- **Demo video / presentation deck links:** replace `links.demoVideo` and `links.deck` (currently `#demo-video` / `#ppt-deck`). The link cards switch from "Link pending" to "Open" automatically.
- **GitHub / event / Zynvo links:** also live in `links.*`, so URL changes happen in one place.
- **Gallery screenshots:** after dropping the three PNGs into `assets/`, set `screenshots.enabled` to `true`; paths are in `screenshots.*`.

The logged benchmark currently mirrors `backend/benchmark_results/metrics_summary.json` (offline `score_face_image` scorer on a 20 real + 20 fake local subset, accuracy 0.80 / precision 0.7143 / recall 1.0 / F1 0.8333 / ROC-AUC 0.985 / mean 43.38 ms). The site explicitly labels it as an offline ViT+FFT benchmark and not the live FF++/raiw verdict path.

## Replace gallery mockups with real screenshots

Drop 4:3 PNGs into `assets/` with these exact names:

- `assets/screenshot-fake.png`
- `assets/screenshot-real.png`
- `assets/screenshot-factcheck.png`

Then set `screenshots.enabled` to `true` in `METRICS_CONFIG` (top of `app.js`). With it enabled, each frame loads its PNG and hides its built-in mockup on success; a failed load keeps the mockup as fallback. With it left `false`, the site makes **zero image requests** and shows the labelled UI mockups, so there are no 404s or broken assets out of the box.

## Interface controls

- **FX: ON / OFF** in the navbar toggles lightning, ambient flash and screen-shake (persisted in `localStorage`; defaults to OFF when `prefers-reduced-motion: reduce` is set).
- **Keyboard:** `↑` / `↓` or `PageUp` / `PageDown` jump slide-by-slide; `Home` / `End` jump to slide 01 / 12. Inputs and editable fields are ignored.
- **Vertical rail (01–12)** and top navbar track the active slide; the top progress bar follows scroll continuously.
- **Flowchart:** click or keyboard-activate any node to inspect its model, thresholds and code path.
