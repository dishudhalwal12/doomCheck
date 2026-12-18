# DoomCheck Mobile (Tauri v2)

Native Android APK + iOS app for DoomCheck, sharing the local FastAPI
backend with the browser extension. All mobile code lives in `mobile/`;
the extension in `../extension/` is untouched by this app.

## Stack

- **Tauri v2** (Rust commands in `src-tauri/src/lib.rs` stream NDJSON
  from the backend via `reqwest` + IPC `Channel` — zero WebView CORS)
- **Vite + TypeScript** (`strict: true`, no `any`) vanilla frontend in
  `src/`: Home/paste-link, radial Truth-Score breakdown + history, and
  the full-screen responsive player (16:9 YouTube embed / 9:16
  Shorts/Reels/X) with streaming checkpoint dots.

## Develop

```bash
npm install --prefix mobile
npm --prefix mobile run dev          # vite on :5173 (browser preview)
cargo tauri dev --config mobile/src-tauri/tauri.conf.json   # desktop shell
```

## Backend for phone testing

USB (zero exposure, recommended):

```bash
adb reverse tcp:8000 tcp:8000        # phone 127.0.0.1:8000 -> this Mac
./scripts/run_backend_mobile.sh      # or the normal 127.0.0.1 backend
```

Wi-Fi LAN (set `DOOMFILTER_API_KEY` in `backend/.env` first):

```bash
./scripts/run_backend_mobile.sh      # binds 0.0.0.0:8000, prints LAN URL
# In the app: gear icon -> Backend URL http://<mac-lan-ip>:8000 + API key
```

## Build Android APK

```bash
cd mobile
ANDROID_NDK_HOME=$NDK_HOME cargo tauri android build --apk --debug --target aarch64
adb install src-tauri/gen/android/app/build/outputs/apk/universal/debug/app-universal-debug.apk
```

The debug APK is signed with the debug key and installs immediately.
For a Play-ready release build, configure a signing keystore in
`src-tauri/gen/android/keystore.properties` (never commit it — see
`mobile/.gitignore`).

Share Sheet: `MainActivity` handles `ACTION_SEND` text shares on both
cold start and `onNewIntent`, extracts the first URL, persists it, and
dispatches `doomcheck-shared-url` into the WebView.

## Build iOS

```bash
cd mobile
cargo tauri ios build                # requires an Apple Developer team for device signing
```

Simulator-only compile check (no signing):

```bash
xcodebuild -project src-tauri/gen/apple/doomcheck-mobile.xcodeproj \
  -scheme doomcheck-mobile_iOS -sdk iphonesimulator \
  -derivedDataPath /tmp/doomcheck-ios-build CODE_SIGNING_ALLOWED=NO build
```

Share Extension: see `ios-share-extension/README.md` for the one-time
Xcode target step (signing/App ID are per-developer).

## Checks

```bash
npm --prefix mobile run build        # tsc --noEmit (strict) + vite build
cd mobile/src-tauri && cargo test    # URL extraction + aspect detection
```
