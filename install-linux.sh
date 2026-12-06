#!/usr/bin/env bash
# Adds "Rebass Studio" to your application menu (with icon). Undo: ./install-linux.sh --remove
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"
if [ "$1" = "--remove" ]; then
  rm -f "$APPS/rebass-studio.desktop" "$ICONS/rebass-studio.png"
  echo "Removed menu entry."; exit 0
fi
"$HERE/run.sh" --version >/dev/null 2>&1 || true      # builds the private virtualenv on first use
mkdir -p "$APPS" "$ICONS"
cp "$HERE/rebass_studio/static/icon.png" "$ICONS/rebass-studio.png"
cat > "$APPS/rebass-studio.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Rebass Studio
Comment=Subwoofer-safe rebassing with automatic quality inspection
Exec="$HERE/run.sh"
Icon=rebass-studio
Terminal=false
Categories=AudioVideo;Audio;AudioEditing;
StartupWMClass=RebassStudio
MimeType=audio/mpeg;audio/x-wav;audio/flac;audio/mp4;
DESK
update-desktop-database "$APPS" >/dev/null 2>&1 || true
echo "Installed. Find 'Rebass Studio' in your application menu."
