#!/usr/bin/env bash
# Build a native Debian (.deb) package for Rebass Studio (Linux amd64 / arm64).
# Usage:
#   ./packaging/build_deb.sh                 # builds for current host architecture
#   ./packaging/build_deb.sh --arch amd64    # builds amd64 .deb
#   ./packaging/build_deb.sh --arch arm64    # builds arm64 .deb
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH="$(dpkg --print-architecture)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      ARCH="${2:?missing arch value}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--arch amd64|arm64]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$ARCH" != "amd64" && "$ARCH" != "arm64" ]]; then
  echo "Unsupported architecture '$ARCH' (expected amd64 or arm64)." >&2
  exit 1
fi

VERSION="$(python3 -c 'import re; print(re.search(r"__version__\s*=\s*\"([^\"]+)\"", open("'"$ROOT"'/rebass_studio/__init__.py").read()).group(1))')"
PKG_NAME="rebass-studio"
DIST_DIR="$ROOT/dist"
STAGE="$(mktemp -d)"
chmod 755 "$STAGE"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$DIST_DIR"
mkdir -p \
  "$STAGE/DEBIAN" \
  "$STAGE/opt/rebass-studio/assets" \
  "$STAGE/usr/bin" \
  "$STAGE/usr/share/applications" \
  "$STAGE/usr/share/icons/hicolor/256x256/apps" \
  "$STAGE/usr/share/icons/hicolor/512x512/apps"

# Copy application package cleanly (no __pycache__ / *.pyc)
cp -r "$ROOT/rebass_studio" "$STAGE/opt/rebass-studio/rebass_studio"
find "$STAGE/opt/rebass-studio" -name "__pycache__" -type d -exec rm -rf {} +
find "$STAGE/opt/rebass-studio" -name "*.pyc" -delete
cp "$ROOT/assets/rebass_studio_logo_cropped.png" "$STAGE/opt/rebass-studio/assets/rebass_studio_logo_cropped.png"
cp "$ROOT/LICENSE" "$STAGE/opt/rebass-studio/LICENSE"

# Launcher script
cat > "$STAGE/usr/bin/rebass-studio" <<'EOF'
#!/usr/bin/env bash
set -e
export PYTHONPATH="/opt/rebass-studio${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m rebass_studio "$@"
EOF
chmod 755 "$STAGE/usr/bin/rebass-studio"

# Desktop entry
cat > "$STAGE/usr/share/applications/rebass-studio.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Rebass Studio
Comment=Pure-sine subwoofer resynthesis with live 20-band RTA and automatic QA
Exec=/usr/bin/rebass-studio
Icon=rebass-studio
Categories=AudioVideo;Audio;AudioEditing;
Terminal=false
StartupNotify=true
StartupWMClass=RebassStudio
MimeType=audio/mpeg;audio/x-wav;audio/flac;audio/mp4;audio/ogg;
EOF
chmod 644 "$STAGE/usr/share/applications/rebass-studio.desktop"

# Icons
cp "$ROOT/packaging/icons/rebass-studio.png" "$STAGE/usr/share/icons/hicolor/256x256/apps/rebass-studio.png"
cp "$ROOT/packaging/icons/rebass-studio-512.png" "$STAGE/usr/share/icons/hicolor/512x512/apps/rebass-studio.png"
chmod 644 \
  "$STAGE/usr/share/icons/hicolor/256x256/apps/rebass-studio.png" \
  "$STAGE/usr/share/icons/hicolor/512x512/apps/rebass-studio.png"

INSTALLED_KB="$(du -sk "$STAGE/opt" "$STAGE/usr" | awk '{s+=$1} END {print s}')"

# Control file (uses native Debian/Ubuntu APT packages — 100% PEP 668 compliant)
cat > "$STAGE/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: sound
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: TAAGLAB
Depends: python3 (>= 3.9), python3-numpy, python3-scipy, ffmpeg
Recommends: zenity | kdialog, chromium | xdg-utils
Description: Pure-sine subwoofer rebass workstation for Linux
 Rebass Studio rebuilds any song's low end using phase-continuous pure-sine
 oscillator resynthesis, song-aware subwoofer window analysis, a live
 zero-crossing oscilloscope and 20-band logarithmic RTA, loudness-matched
 A/B monitor slots, and automatic 12-point quality inspection.
EOF

# Maintainer scripts
for hook in postinst postrm; do
  cat > "$STAGE/DEBIAN/$hook" <<'EOF'
#!/usr/bin/env bash
set -e
update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
EOF
  chmod 755 "$STAGE/DEBIAN/$hook"
done

find "$STAGE/opt" "$STAGE/usr" -type d -exec chmod 755 {} +
OUT_DEB="$DIST_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$STAGE" "$OUT_DEB"

(cd "$DIST_DIR" && sha256sum *.deb > SHA256SUMS.txt)
echo "Built: $OUT_DEB"
echo "Checksums updated: $DIST_DIR/SHA256SUMS.txt"
