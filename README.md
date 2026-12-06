<p align="center">
  <img src="assets/rebass_studio_logo_cropped.png" alt="Rebass Studio" width="520">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Linux%20Only-FF0033?style=flat-square" alt="Linux Only">
  <img src="https://img.shields.io/badge/Debian%20%2F%20Ubuntu-amd64%20%26%20arm64-12141A?style=flat-square" alt="Debian amd64 & arm64">
  <img src="https://img.shields.io/badge/Release-v3.5.1-FF0033?style=flat-square" alt="v3.5.1">
  <img src="https://img.shields.io/badge/License-MIT-12141A?style=flat-square" alt="MIT License">
</p>

**Rebass Studio** is a standalone, offline Linux audio workstation that rebuilds any song's low end for car-audio and home subwoofers—using **pure-sine oscillator resynthesis**, multi-core processing, and automatic 12-point quality inspection.

---

## Features

- **Pure-Sine Subwoofer Resynthesis:** Tracks the song's dominant bass pitch frame-by-frame (McLeod NSDF) and drives a continuous-phase oscillator at the octave-folded pitch inside your chosen subwoofer window (`18 Hz` and up), keeping cone movement clean and sinusoidal.
- **Song-Aware Sub Window Analysis:** Drop in MP3, WAV, FLAC, M4A, OGG, or OPUS—Rebass Studio analyzes the track's bass notes and offers **Ultra Low**, **Deep**, **Balanced**, and **Punchy** windows around your target tuning, auto-selecting the cleanest fit (`★ AUTO`).
- **7 One-Click Styles + Auto Bassline Match + 9 Precision Faders:** *Smooth Sub*, *808 Punch*, *SPL / Demo*, *Glide Sub*, *Warm Octave*, *Crunchy Sub*, and *Rolling 808* (true polyphonic decaying sine tails), a one-click **`★ AUTO`** bassline analyzer that dials custom numbers tailored to the song's note length, attack punch, dynamics, and pitch slides, plus Sine / Triangle / Square waveforms and touch-and-mouse precision fader bars (`±1` step wheel, click value to type, double-click label to reset).
- **3-Tab Display Bay (Waveform + VU / 20-Band RTA / Full-Range Response):** Switch between a full-height live zero-crossing oscilloscope + bottom-anchored stereo VU meter, a `20 Hz – 20 kHz` 20-band logarithmic RTA (8192-pt FFT) with falling & fading peak caps, and a `20 Hz – 20 kHz` Before/After Frequency Response + Predominant Bassline telemetry breakdown.
- **Loudness-Matched A/B Monitor Deck:** Audition **Original** vs **Rebass**, or click **`← Copy B to A`** to compare two different rebasses side-by-side with independent pre-analyser playback volume and mute.
- **12-Point Automatic QA Diagnostics + Live Fix Hints:** Every render is decoded and inspected for clipping, 4× true peak, limiter load, sub purity, muddiness, subsonic waste, mono phase, vocals, highs, and DC offset—with always-on **`HOW TO FIX`** hover guidance on any flagged tile.
- **10 Cyberpunk Themes + Dark / Light Mode:** Choose from 10 accent colors (Cyber Crimson default) and Dark or Light mode, all persisted locally.
- **100% Local & Private:** No accounts, no AI APIs, no telemetry, and nothing ever leaves your computer.

---

## Quick Start Tutorial

1. **Drop in a song (`CH-01 // INPUT`):** Drag and drop any MP3, WAV, FLAC, M4A, OGG, or OPUS file (or click **BROWSE**). Rebass Studio immediately analyzes the song's bass notes and bassline rhythm.
2. **Set your subwoofer target (`Tune song to`):** Dial in your subwoofer or enclosure tuning (`18–60 Hz`). The **Sub Window** chips (**Ultra Low**, **Deep**, **Balanced**, **Punchy**) automatically highlight the cleanest fit (**`★ AUTO`**)—or click any window to override it. Optional **Speed** and **Pitch** faders let you slow or pitch-shift the track.
3. **Pick a style (or click `★ AUTO`):** Keep **Smooth Sub** for the cleanest pure-sine low end, click **`★ AUTO: <STYLE>`** to apply custom numbers tailored to that song's bassline, or fine-tune any of the 9 faders in **Advanced Synthesis Matrix** (drag, tap `−`/`+`, scroll wheel `±1` step, `Shift+wheel` fast, click a value to type, double-click a label to reset).
4. **Click `REBASS`:** The multi-core engine synthesizes the new sub-bass, runs the 12-point quality inspection, and loads the result into **Slot B**.
5. **Audition & A/B compare (`AB-05`):** Press **Play** (or `Space`) and switch between **Slot A** (`A`) and **Slot B** (`B`) with **Match** loudness enabled. Want to compare two different rebasses? Click **`← Copy B to A`**, tweak your faders, hit **`REBASS`** again, and switch back and forth. Use the 3 display tabs (**`WAVEFORM + VU`**, **`20-BAND RTA`**, **`RESPONSE`**) to visually inspect the sine wave and frequency shift.
6. **Check Diagnostics & Export:** Glance at **`QA-06 // DIAGNOSTICS`**—if any LED is amber or red, hover over it for an instant **`HOW TO FIX`** tip. Click **`EXPORT OPTIONS`** to choose **WAV 16-bit**, **FLAC 16-bit**, or **MP3 320k**, set a custom filename or destination folder, pick **Export A** or **Export B**, and hit **`SAVE / EXPORT`**.

---

## Screenshots

### Live Waveform Oscilloscope & Full-Bandwidth VU
![Live Waveform Oscilloscope & Full-Bandwidth VU](docs/screenshots/waveform-vu.png)

### 20-Band Logarithmic RTA (`20 Hz – 20 kHz`)
![20-Band Logarithmic RTA](docs/screenshots/rta-20band.png)

### Full-Range Frequency Response & Before/After Bass Breakdown
![Frequency Response & Before/After Bass Breakdown](docs/screenshots/response-breakdown.png)

### Settings, 10 Cyberpunk Accent Themes & UI Scaling
![Settings & Appearance Themes](docs/screenshots/settings-themes.png)

---

## Install on Debian / Ubuntu (`amd64` & `arm64`)

Download the `.deb` matching your architecture from the [Releases](https://github.com/taaglab/rebass-studio/releases) page and install it with `apt` (automatically installs `python3-numpy`, `python3-scipy`, and `ffmpeg`):

```bash
# x86_64 (amd64)
sudo apt install ./rebass-studio_3.5.1_amd64.deb

# ARM64 (arm64 — Raspberry Pi, ARM Linux tablets/laptops)
sudo apt install ./rebass-studio_3.5.1_arm64.deb
```

Launch **Rebass Studio** from your desktop application menu or run `rebass-studio` in a terminal.

To build the `.deb` locally on your machine:

```bash
./packaging/build_deb.sh                 # builds for your current arch
./packaging/build_deb.sh --arch amd64    # or --arch arm64
```

---

## Run from Source (Linux)

Uses an isolated virtual environment so Debian 13 (Trixie) and Ubuntu 24.04+ users never hit PEP 668 (`externally-managed-environment`) errors:

```bash
sudo apt update && sudo apt install -y python3 python3-venv ffmpeg
git clone https://github.com/taaglab/rebass-studio.git && cd rebass-studio
./run.sh
```

Or run the test suite manually inside a `venv`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

---

## Project Layout

```text
assets/                  Custom Rebass Studio logo artwork
packaging/               Debian .deb build script (build_deb.sh) & 256/512px icons
rebass_studio/           DSP resynthesis, bass analyzer, 12-point QA, local HTTP engine & HUD UI
tests/                   Unit & end-to-end HTTP test suite (21 tests)
.github/workflows/       CI test workflow + native dual-arch (amd64/arm64) Debian release pipeline
```

## License

MIT © TAAGLAB
