<p align="center">
  <img src="assets/rebass_studio_logo_cropped.png" alt="Rebass Studio" width="520">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Linux%20Only-FF0033?style=flat-square" alt="Linux Only">
  <img src="https://img.shields.io/badge/Debian%20%2F%20Ubuntu-amd64%20%26%20arm64-12141A?style=flat-square" alt="Debian amd64 & arm64">
  <img src="https://img.shields.io/badge/Release-v3.5.0-FF0033?style=flat-square" alt="v3.5.0">
  <img src="https://img.shields.io/badge/License-MIT-12141A?style=flat-square" alt="MIT License">
</p>

**Rebass Studio** is a standalone, offline Linux audio workstation that rebuilds any song's low end for car-audio and home subwoofers—using **pure-sine oscillator resynthesis**, multi-core processing, and automatic 12-point quality inspection.

---

## Features

- **Pure-Sine Subwoofer Resynthesis:** Tracks the song's dominant bass pitch frame-by-frame (McLeod NSDF) and drives a continuous-phase oscillator at the octave-folded pitch inside your chosen subwoofer window (`18 Hz` and up), keeping cone movement clean and sinusoidal.
- **Song-Aware Sub Window Analysis:** Drop in MP3, WAV, FLAC, M4A, OGG, or OPUS—Rebass Studio analyzes the track's bass notes and offers **Ultra Low**, **Deep**, **Balanced**, and **Punchy** windows around your target tuning, auto-selecting the cleanest fit (`★ AUTO`).
- **7 One-Click Styles + 9 Precision Faders:** *Smooth Sub*, *808 Punch*, *SPL / Demo*, *Glide Sub*, *Warm Octave*, *Crunchy Sub*, and *Rolling 808* (true polyphonic decaying sine tails), plus Sine / Triangle / Square waveforms and touch-and-mouse precision horizontal fader bars (`±1` step wheel, click to type, double-click label to reset).
- **Live Zero-Crossing Oscilloscope & 20-Band Logarithmic RTA:** Switch between a dominant live waveform scope + full-bandwidth (`20 Hz – 20 kHz`) stereo VU deck and a 20-band logarithmic RTA (`20 Hz – 16 kHz`, 8192-pt FFT) with falling & fading peak-hold caps and sub-window highlight.
- **Loudness-Matched A/B Monitor Deck:** Audition **Original** vs **Rebass**, or click **`← Copy B to A`** to compare two different rebasses side-by-side with independent pre-analyser playback volume and mute.
- **12-Point Automatic QA Diagnostics + Live Fix Hints:** Every render is decoded and inspected for clipping, 4× true peak, limiter load, sub purity, muddiness, subsonic waste, mono phase, vocals, highs, and DC offset—with always-on **`HOW TO FIX`** hover guidance on any flagged tile.
- **10 Cyberpunk Themes + Dark / Light Mode:** Choose from 10 accent colors (Cyber Crimson default) and Dark or Light mode, all persisted locally.
- **100% Local & Private:** No accounts, no AI APIs, no telemetry, and nothing ever leaves your computer.

---

## Screenshots

Drop your live Waveform + VU and 20-Band RTA screenshots into [`docs/screenshots/`](docs/screenshots/) (for example `waveform-vu.png` and `rta-20band.png`) and link them here:

```markdown
![Waveform + VU](docs/screenshots/waveform-vu.png)
![20-Band RTA](docs/screenshots/rta-20band.png)
```

---

## Install on Debian / Ubuntu (`amd64` & `arm64`)

Download the `.deb` matching your architecture from the [Releases](https://github.com/taaglab/rebass-studio/releases) page and install it with `apt` (automatically installs `python3-numpy`, `python3-scipy`, and `ffmpeg`):

```bash
# x86_64 (amd64)
sudo apt install ./rebass-studio_3.5.0_amd64.deb

# ARM64 (arm64 — Raspberry Pi, ARM Linux tablets/laptops)
sudo apt install ./rebass-studio_3.5.0_arm64.deb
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
