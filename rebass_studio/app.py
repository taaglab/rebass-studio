"""Desktop launcher: runs the engine in-process and shows it in its own native-style window.

Window preference: pywebview (if installed) -> Chrome/Chromium/Edge/Brave in app mode
(own window, own profile, no tabs or address bar) -> default browser as a last resort.
Closing the window quits the program.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import __version__, server

CANDIDATES = {
    "linux": ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
              "microsoft-edge", "microsoft-edge-stable", "brave-browser"],
    "darwin": ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
               "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
               "/Applications/Chromium.app/Contents/MacOS/Chromium",
               "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"],
    "win32": [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"],
}


def data_dir() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home())) / "RebassStudio"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "rebass-studio"


def find_chromium() -> str | None:
    key = "win32" if sys.platform.startswith("win") else ("darwin" if sys.platform == "darwin" else "linux")
    for c in CANDIDATES[key]:
        p = c if os.path.isabs(c) else shutil.which(c)
        if p and os.path.exists(p):
            return p
    return None


def _prepare_profile(profile: Path):
    """Dedicated profile; ask where to save downloads (so Export shows a Save dialog)."""
    d = profile / "Default"
    d.mkdir(parents=True, exist_ok=True)
    pref = d / "Preferences"
    try:
        data = json.loads(pref.read_text())
    except (OSError, ValueError):
        data = {}
    data.setdefault("download", {})["prompt_for_download"] = True
    data.setdefault("profile", {})["exit_type"] = "Normal"
    pref.write_text(json.dumps(data))


def run_window(url: str, httpd) -> int:
    try:
        import webview                                   # optional: pip install pywebview
        webview.create_window("Rebass Studio", url, width=1280, height=900, background_color="#000000")
        webview.start()
        return 0
    except ImportError:
        pass
    exe = find_chromium()
    if exe:
        profile = data_dir() / "window-profile"
        _prepare_profile(profile)
        cmd = [exe, f"--app={url}", f"--user-data-dir={profile}", "--window-size=1280,900",
               "--class=RebassStudio", "--name=RebassStudio", "--no-first-run",
               "--no-default-browser-check", "--disable-features=Translate",
               "--ozone-platform-hint=auto", "--autoplay-policy=no-user-gesture-required"]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return proc.wait()                               # window closed == program closed
    print("No Chrome/Chromium/Edge found; opening your default browser instead.")
    import webbrowser
    webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0


def main(port: int = 8765) -> int:
    try:
        httpd = server.start(port)
    except Exception as e:
        msg = f"Rebass Studio cannot start: {e}"
        print(msg, file=sys.stderr)
        return 1
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"Rebass Studio {__version__} · engine on {url}")
    code = run_window(url, httpd)
    httpd.shutdown()
    return code or 0
