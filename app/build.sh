#!/bin/bash
# Build dist/Modelz.app: the SwiftUI agent monitor plus a self-contained modelz (its own Python 3.12).
# Usage: app/build.sh [--install]   (--install copies the app to /Applications)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/Modelz.app"
C="$APP/Contents"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/pyproject.toml")"

rm -rf "$APP"
mkdir -p "$C/MacOS" "$C/Resources"

echo "== compiling app"
swiftc -O -swift-version 5 -parse-as-library -target arm64-apple-macos14.0 \
  "$ROOT/app/Modelz.swift" -o "$C/MacOS/Modelz"

echo "== icon"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$ROOT" && uv run --quiet python app/make_icon.py "$TMP/icon.png")
mkdir "$TMP/Modelz.iconset"
for s in 16 32 128 256 512; do
  sips -z $s $s "$TMP/icon.png" --out "$TMP/Modelz.iconset/icon_${s}x${s}.png" >/dev/null
  sips -z $((s * 2)) $((s * 2)) "$TMP/icon.png" --out "$TMP/Modelz.iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$TMP/Modelz.iconset" -o "$C/Resources/Modelz.icns"

cat > "$C/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Modelz</string>
  <key>CFBundleDisplayName</key><string>Modelz</string>
  <key>CFBundleIdentifier</key><string>com.subtoferalsloth11.modelz</string>
  <key>CFBundleExecutable</key><string>Modelz</string>
  <key>CFBundleIconFile</key><string>Modelz</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

echo "== bundling python + modelz"
# A uv-managed python-build-standalone install (relocatable), never a venv.
uv python install --quiet 3.12
PY="$(uv python list 3.12 --only-installed --managed-python --output-format json | jq -r '.[0].path')"
PYROOT="$(cd "$(dirname "$(readlink -f "$PY")")/.." && pwd -P)"
MZ="$C/Resources/modelz"
cp -R "$PYROOT" "$MZ"
rm -rf "$MZ/lib/python3.12/EXTERNALLY-MANAGED" "$MZ/lib/python3.12/test" "$MZ/lib/python3.12/idlelib" \
  "$MZ/lib/python3.12/tkinter" "$MZ/lib/python3.12/turtledemo" "$MZ"/lib/libtcl* "$MZ"/lib/libtk* "$MZ"/lib/tcl* "$MZ"/lib/tk*
# Exact versions from uv.lock, so the app runs what the tests ran.
(cd "$ROOT" && uv export --quiet --frozen --no-dev --no-hashes --no-emit-project -o "$TMP/requirements.txt")
uv pip install --quiet --python "$MZ/bin/python3.12" --compile-bytecode -r "$TMP/requirements.txt"
uv pip install --quiet --python "$MZ/bin/python3.12" --compile-bytecode --no-deps "$ROOT"
# Console scripts carry absolute shebangs into dist/; replace modelz's with a relocatable launcher.
cat > "$MZ/bin/modelz" <<'SH'
#!/bin/sh
# modelz bundled in Modelz.app (works through symlinks, e.g. ~/.local/bin/modelz)
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
exec "$HERE/python3.12" -m modelz.cli "$@"
SH
chmod +x "$MZ/bin/modelz"
if find "$MZ" -type l -lname '/*' | grep .; then echo "absolute symlinks left in bundle" >&2; exit 1; fi

echo "== signing"
codesign --force --deep --sign - "$APP"
du -sh "$APP"

if [[ "${1:-}" == "--install" ]]; then
  pkill -x Modelz || true
  rm -rf /Applications/Modelz.app
  ditto "$APP" /Applications/Modelz.app
  echo "installed /Applications/Modelz.app"
fi
