"""Listen to a song's bass and suggest sub windows that fit it.

Octave folding keeps each note's name but moves it into the window, so the question for a
given song is: where do *its* bass notes land? A window that puts the main notes in the middle
(not on an edge) sounds the cleanest. We histogram the song's bass pitch (weighted by loudness)
and score candidate windows against it.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from .dsp import SR, track_pitch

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


def profile_bassline(x: np.ndarray, max_seconds: float = 150.0) -> dict:
    """Measure rhythmic, dynamic, and pitch-glide traits of the track's bassline so we can
    recommend a matching style preset and tailored synthesis parameters."""
    n = len(x)
    seg = int(max_seconds * SR)
    if n > seg:
        a = (n - seg) // 2
        x = x[a:a + seg]
    mono = x.mean(axis=1).astype(np.float64)
    trk = sosfiltfilt(butter(2, [22, 180], "band", fs=SR, output="sos"), mono)
    xd = resample_poly(trk, 1, 16)
    fs = SR / 16
    env = maximum_filter1d(np.abs(xd), size=max(3, int(0.030 * fs)))
    env = uniform_filter1d(env, size=max(3, int(0.015 * fs)))
    p95 = float(np.percentile(env, 95)) + 1e-12
    p99 = float(np.percentile(env, 99)) + 1e-12
    if p95 < 1e-5:
        return {"empty": True}
    active = env[env > 0.08 * p95]
    duty = float(len(active) / max(1, len(env)))
    rms_act = float(np.sqrt(np.mean(active ** 2))) + 1e-12
    crest_db = float(20.0 * np.log10(p99 / rms_act))

    # Median & 75th-percentile active note run lengths (staccato vs sustained 808)
    hi_mask = env > 0.35 * p95
    d = np.diff(hi_mask.astype(int), prepend=0, append=0)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    durs_ms = (ends - starts) / fs * 1000.0
    med_dur_ms = float(np.median(durs_ms)) if len(durs_ms) else 250.0
    p75_dur_ms = float(np.percentile(durs_ms, 75)) if len(durs_ms) else 500.0

    # Attack sharpness (kick-transient onset slope relative to body)
    pos_slope = np.maximum(0.0, np.diff(env)) * fs
    punch_ratio = float(np.percentile(pos_slope, 99) / p95)

    # Pitch glide activity (fraction of consecutive voiced frames sliding 0.15–2.5 st)
    _, f0, voiced = track_pitch(trk, xd=xd)
    v_pair = voiced[:-1] & voiced[1:]
    if np.any(v_pair):
        steps_st = np.abs(12.0 * np.log2(np.maximum(f0[1:][v_pair], 1.0) / np.maximum(f0[:-1][v_pair], 1.0)))
        glide_frac = float(np.mean((steps_st > 0.15) & (steps_st < 2.5)))
    else:
        glide_frac = 0.0

    # Original sub (22-70 Hz) vs upper-bass (70-160 Hz) balance
    sub_b = sosfiltfilt(butter(2, [22, 70], "band", fs=fs, output="sos"), xd)
    up_b = sosfiltfilt(butter(2, [70, 160], "band", fs=fs, output="sos"), xd)
    sub_ratio_db = float(20.0 * np.log10((np.sqrt(np.mean(sub_b ** 2)) + 1e-9) / (np.sqrt(np.mean(up_b ** 2)) + 1e-9)))
    return {
        "empty": False,
        "duty": round(duty, 2),
        "crest_db": round(crest_db, 1),
        "med_dur_ms": round(med_dur_ms),
        "p75_dur_ms": round(p75_dur_ms),
        "punch_ratio": round(punch_ratio, 1),
        "glide_frac": round(glide_frac, 2),
        "sub_ratio_db": round(sub_ratio_db, 1),
    }


def recommend_style(profile: dict | None, best_lo: float = 25.0) -> dict | None:
    """Turn a bassline profile into a recommended style preset + custom-tailored parameters."""
    if not profile or profile.get("empty"):
        return None
    med_dur = float(profile["med_dur_ms"])
    crest = float(profile["crest_db"])
    punch_r = float(profile["punch_ratio"])
    glide_f = float(profile["glide_frac"])
    sub_db = float(profile["sub_ratio_db"])

    # Tailored continuous parameters derived directly from the bassline's actual acoustics
    # 1. Leveling: spiky high-crest tracks need firmer envelope leveling; already-flat tracks need less
    leveling = int(round(np.clip(22.0 + (crest - 3.5) * 8.5, 25.0, 75.0)))
    # 2. Sustain / overlap: follow the natural note hold length (staccato = 0%, long 808s = 30-55%)
    if med_dur < 220:
        sustain = 0
    elif med_dur < 400:
        sustain = int(round(np.clip((med_dur - 220) / 180.0 * 18.0, 0.0, 18.0)))
    else:
        sustain = int(round(np.clip(18.0 + (med_dur - 400) / 700.0 * 38.0, 18.0, 56.0)))
    # 3. 808 punch: strong attack slope -> crisp pitch-drop transient; smooth attacks -> 0%
    if punch_r >= 35.0:
        punch = int(round(np.clip((punch_r - 28.0) * 2.2, 20.0, 50.0)))
    elif punch_r >= 28.0:
        punch = int(round(np.clip((punch_r - 25.0) * 2.0, 5.0, 18.0)))
    else:
        punch = 0
    # 4. Pitch glide: tracks with noticeable bass bends get smoother portamento; stepped notes stay tight
    if glide_f >= 0.14:
        glide_ms = int(round(np.clip(35.0 + (glide_f - 0.14) * 450.0, 35.0, 110.0)))
    elif glide_f >= 0.09:
        glide_ms = int(round(np.clip(10.0 + (glide_f - 0.09) * 300.0, 10.0, 26.0)))
    else:
        glide_ms = 4
    # 5. Subtle 2nd harmonic warmth if bass is upper-bass-dominant or tuned ultra-low
    oct2 = 20 if (best_lo <= 22 or sub_db < -1.5) else 0
    # 6. Sub level: keep 85% baseline, slightly gentler (80%) if very spiky/upper-heavy to protect vocals
    amount = 80 if crest >= 7.5 else 85

    # Choose the best matching headline style
    if glide_f >= 0.15:
        preset, style_name = "glide", "Glide Sub"
        trait = f"gliding bass bends ({int(glide_f * 100)}% slide)"
    elif med_dur >= 520 and punch_r < 34.0:
        preset, style_name = "rolling", "Rolling 808"
        trait = f"long sustained bass holds (~{int(med_dur)} ms notes)"
    elif punch_r >= 36.0:
        preset, style_name = "punch808", "808 Punch"
        trait = f"snappy percussive attacks ({int(med_dur)} ms notes, high attack slope)"
    elif oct2 > 0:
        preset, style_name = "warm", "Warm Octave"
        trait = f"upper-bass heavy source ({sub_db:+.1f} dB sub/upper)"
    else:
        preset, style_name = "smooth", "Smooth Sub"
        trait = f"clean balanced bassline (~{int(med_dur)} ms notes, {crest:.1f} dB crest)"

    reason = (
        f"Detected {trait}. Tailored: {amount}% sub, {sustain}% overlap, "
        f"{punch}% punch, {leveling}% leveling, {glide_ms} ms glide"
        + (f", {oct2}% 2nd harmonic." if oct2 else ".")
    )
    return {
        "preset": preset,
        "style_name": style_name,
        "reason": reason,
        "params": {
            "wave": "sine",
            "amount": amount,
            "sustain": sustain,
            "punch": punch,
            "leveling": leveling,
            "glide_ms": glide_ms,
            "octave_2": oct2,
            "upper_bass": 0,
        },
        "profile": profile,
    }
