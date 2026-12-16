#!/usr/bin/env bash
# Build deterministic DoomFilter extension packages into dist/:
#   doomfilter-chrome-<VERSION>.zip   (unzip + Load Unpacked in Chrome/Brave/Edge)
#   doomfilter-firefox-<VERSION>.xpi  (zip-format XPI for Firefox temporary install)
#   SHA256SUMS.txt
# Usage: ./scripts/package_extension.sh [VERSION]   (default: manifest.json version)
set -euo pipefail

VERSION="${1:-}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="$ROOT_DIR/extension"
DIST_DIR="$ROOT_DIR/dist"

if [[ -z "$VERSION" ]]; then
  VERSION="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "$EXT_DIR/manifest.json")"
fi

CHROME_ZIP="$DIST_DIR/doomfilter-chrome-${VERSION}.zip"
FIREFOX_XPI="$DIST_DIR/doomfilter-firefox-${VERSION}.xpi"

mkdir -p "$DIST_DIR"
rm -f "$CHROME_ZIP" "$FIREFOX_XPI"

# Deterministic zip: sorted entries, fixed 1980 timestamps/permissions, so
# rebuilding the same tree yields identical hashes on the same toolchain.
python3 - "$EXT_DIR" "$CHROME_ZIP" "$FIREFOX_XPI" <<'PY'
import json
import sys
import zipfile
from pathlib import Path

ext_dir = Path(sys.argv[1])
outputs = [Path(sys.argv[2]), Path(sys.argv[3])]
files = sorted(
    path for path in ext_dir.rglob("*")
    if path.is_file() and path.name != ".DS_Store"
)
fixed_time = (1980, 1, 1, 0, 0, 0)
for index, out in enumerate(outputs):
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(ext_dir).as_posix(), date_time=fixed_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            data = path.read_bytes()
            if path.name == "manifest.json":
                # Source manifest carries BOTH background keys so unpacked
                # extension/ works in Chrome 121+ (service_worker) and
                # Firefox 121+ (scripts). Each package strips the other key:
                # Chrome zip keeps only service_worker; Firefox xpi keeps
                # only scripts (which is also what web-ext lint gates on).
                manifest = json.loads(data)
                if index == 0:
                    manifest["background"] = {"service_worker": "background.js"}
                else:
                    manifest["background"] = {"scripts": ["background.js"]}
                    # Firefox: strip the world:"MAIN" yt_pot_sniffer entry
                    # (web-ext lint may warn on world:"MAIN"). Tier 1 still
                    # works via the popup's MAIN-world executeScript +
                    # performance.getEntriesByType fallback; the sniffer is
                    # purely an accelerator. Chrome zip keeps the entry.
                    manifest["content_scripts"] = [
                        cs for cs in manifest.get("content_scripts", [])
                        if cs.get("world") != "MAIN"
                        and "yt_pot_sniffer.js" not in (cs.get("js") or [])
                    ]
                data = json.dumps(manifest, indent=2, sort_keys=True).encode()
            zf.writestr(info, data)
PY

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$DIST_DIR" && sha256sum "$(basename "$CHROME_ZIP")" "$(basename "$FIREFOX_XPI")" > SHA256SUMS.txt)
else
  (cd "$DIST_DIR" && shasum -a 256 "$(basename "$CHROME_ZIP")" "$(basename "$FIREFOX_XPI")" > SHA256SUMS.txt)
fi

echo "Created $CHROME_ZIP"
echo "Created $FIREFOX_XPI"
echo "Created $DIST_DIR/SHA256SUMS.txt"
