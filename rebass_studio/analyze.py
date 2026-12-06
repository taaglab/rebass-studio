"""Listen to a song's bass and suggest sub windows that fit it.

Octave folding keeps each note's name but moves it into the window, so the question for a
given song is: where do *its* bass notes land? A window that puts the main notes in the middle
(not on an edge) sounds the cleanest. We histogram the song's bass pitch (weighted by loudness)
and score candidate windows against it.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .dsp import SR

LO_F, HI_F, STEP = 20.0, 200.0, 0.01            # histogram: log2 frequency bins, 0.01 octave wide
EDGES = np.arange(np.log2(LO_F), np.log2(HI_F) + STEP, STEP)
CENTERS = 2.0 ** ((EDGES[:-1] + EDGES[1:]) / 2)
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_histogram(x: np.ndarray, max_seconds: float = 150.0) -> np.ndarray:
    """Loudness-weighted histogram of the bass pitch (one weight per period of the waveform)."""
    n = len(x)
    seg = int(max_seconds * SR)
    if n > seg:                                   # analyse the middle of the song
        a = (n - seg) // 2
        x = x[a:a + seg]
    mono = x.mean(axis=1).astype(np.float64)
    trk = sosfiltfilt(butter(2, [22, 190], "band", fs=SR, output="sos"), mono)
    env = sosfiltfilt(butter(2, 25, "low", fs=SR, output="sos"), np.abs(trk)) * (np.pi / 2)
    floor = 0.05 * float(np.percentile(env, 99)) + 1e-12
    pos = np.where(env > floor, trk, 0.0) > 0
    rising = np.flatnonzero(~pos[:-1] & pos[1:]) + 1
    hist = np.zeros(len(CENTERS))
    if len(rising) < 8:
        return hist
    per = np.diff(rising)
    f = SR / per
    mid = rising[:-1] + per // 2
    w = env[mid] ** 2 * per                        # energy of that cycle
    ok = (f >= LO_F) & (f < HI_F) & (env[mid] > floor)
    idx = np.floor((np.log2(f[ok]) - EDGES[0]) / STEP).astype(int)
    idx = np.clip(idx, 0, len(hist) - 1)
    np.add.at(hist, idx, w[ok])
    return hist


def _name(f: float) -> str:
    m = int(round(69 + 12 * np.log2(f / 440.0)))
    return f"{NOTES[m % 12]}{m // 12 - 1}"


def _images(f: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """log2 of where each frequency lands in the window [lo, hi], mirroring dsp.fold_frequencies:
    the highest octave image at or under `hi`; if that misses `lo` (window under an octave)
    take the nearer of the two neighbouring images. Notes below `lo` stay put (lost)."""
    lf = np.log2(f)
    k = np.maximum(0.0, np.ceil(lf - np.log2(hi)))
    img = lf - k
    gap = (k > 0) & (img < np.log2(lo))
    up_closer = (img + 1 - np.log2(hi)) < (np.log2(lo) - img)
    return np.where(gap & up_closer, img + 1, img)


def _fit(hist, scale, lo, hi):
    """Share (0..1) of the song's bass energy that lands cleanly inside the window (not on an edge)."""
    img = _images(CENTERS * scale, lo, hi)
    edge = np.minimum(img - np.log2(lo), np.log2(hi) - img)      # octaves inside the nearest edge
    fit = np.clip((edge + 0.06) / 0.12, 0.0, 1.0)
    return float((hist * fit).sum() / hist.sum())


def suggest(hist: np.ndarray, scale: float = 1.0, tune: float = 30.0) -> dict:
    """Suggest windows for this song around the user's subwoofer tuning `tune` (Hz).
    `scale` = pitch ratio applied by slowing/pitching the track."""
    tune = float(min(60.0, max(18.0, tune)))
    cap = min(100.0, max(60.0, 1.9 * tune))                    # keep it subwoofer territory
    shapes = (
        ("ultra", "Ultra Low", 0.72, 0.88, 1.55),
        ("deep", "Deep", 1.0, 1.08, 1.5),
        ("balanced", "Balanced", 1.0, 1.15, 1.9),
        ("punchy", "Punchy", 1.15, 1.4, 1.8),
    )
    tot = float(hist.sum())

    def window(a, b, ratio, scorer):
        cands = []
        lo_a = max(18.0, tune * a)
        lo_b = max(lo_a, tune * b)
        for lo in np.arange(lo_a, lo_b + 0.01, 0.5):
            hi = min(cap, lo * ratio)
            if hi >= lo * 1.5 - 1e-9:
                cands.append((scorer(lo, hi), -lo, lo, hi))
        return max(cands)[2:] if cands else (lo_a, min(cap, lo_a * 1.5))

    if tot <= 0:                                               # no usable bass found: plain defaults
        return {"notes": [], "options": [
            {"id": i, "label": lab, "lo": int(round(window(a, b, r, lambda lo, hi: 0)[0])),
             "hi": int(round(window(a, b, r, lambda lo, hi: 0)[1])), "fit": None, "landing": ""}
            for i, lab, a, b, r in shapes]}
    f = CENTERS * scale
    semis = np.round(12 * np.log2(f / 440.0)).astype(int) % 12
    pc = np.bincount(semis, weights=hist, minlength=12)
    order = np.argsort(pc)[::-1]
    notes = [{"name": NOTES[(int(i) + 9) % 12], "share": round(float(pc[i] / tot) * 100)}
             for i in order[:3] if pc[i] / tot > 0.08]
    f_top = float(f[int(np.argmax(np.where(semis == int(order[0]), hist, 0.0)))])   # main note's loudest frequency
    options = []
    for oid, label, a, b, r in shapes:
        lo, hi = window(a, b, r, lambda lo, hi: _fit(hist, scale, lo, hi))
        lo, hi = int(round(lo)), int(round(hi))
        img = 2.0 ** float(_images(np.array([f_top]), lo, hi)[0])
        options.append({"id": oid, "label": label, "lo": lo, "hi": hi,
                        "fit": round(_fit(hist, scale, lo, hi) * 100),
                        "landing": f"{_name(f_top)} lands at {img:.0f} Hz"})
    return {"notes": notes, "options": options}
