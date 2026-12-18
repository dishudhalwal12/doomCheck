# Screenshot drop zone

Drop three real captures here. The showcase gallery in `../index.html` loads these exact filenames automatically and hides its built-in UI mockup once an image loads successfully:

| File | Suggested content | Notes |
| --- | --- | --- |
| `screenshot-fake.png` | Popup + checkpoint overlay in the crimson **Deepfake Detected** state | 1600 × 1200 px (4:3) or any 4:3 capture; `object-fit: cover` fills the frame |
| `screenshot-real.png` | Forensics telemetry / **AUTHENTIC** report with no checkpoint | 1600 × 1200 px (4:3) |
| `screenshot-factcheck.png` | Live fact-check overlay card with timestamp and clickable sources | 1600 × 1200 px (4:3) |

Until the PNGs are added, the site shows hand-built HTML/CSS mockups (labelled "UI mockup" so they are never mistaken for real captures) and makes no image requests. When all three files are in place, set `screenshots.enabled: true` in `METRICS_CONFIG` at the top of `../app.js` — the gallery then loads the real captures and hides the mockups.

## Brand / landing artwork

- `doom-logo.jpg` — copied from the second-most-recent image in Downloads (`Doctor Doom trendy photo 👽⚡.jpg`); used as the topbar/footer logo and the source for `favicon.png`.
- `doom-landing.webp` — built from the most-recent image in Downloads (`download.jpg`); original artwork kept, connected white background converted to transparency so it sits cleanly on the dark landing slide without a white box.
