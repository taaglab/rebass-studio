"""Objective inspection of a finished track, measured on the decoded output file."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt, welch

from .dsp import SR, WORKERS


def _mono_f32(x: np.ndarray) -> np.ndarray:
    """Stereo -> mono float32 in chunks without full-length temporaries."""
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    n = len(x)
    out = np.empty(n, dtype=np.float32)
    step = 524_288
    half = np.float32(0.5)
    for i in range(0, n, step):
        j = min(n, i + step)
        np.add(x[i:j, 0], x[i:j, 1], out=out[i:j])
        out[i:j] *= half
    return out


def _psd(mono: np.ndarray, nper=16384):
    """Streaming Welch PSD (Hann window, 50% overlap, constant detrend) in small batches (~16 MB peak
    instead of ~350 MB for a full-track scipy.signal.welch spectrogram matrix)."""
    n = len(mono)
    if n < nper:
        return welch(mono, fs=SR, nperseg=min(nper, n), noverlap=min(nper, n) // 2, window="hann")
    step = nper // 2
    n_seg = (n - nper) // step + 1
    win = get_window("hann", nper, fftbins=True).astype(np.float64)
    scale = 1.0 / (SR * float(np.dot(win, win)))
    acc = np.zeros(nper // 2 + 1, dtype=np.float64)
    batch = 32
    view = np.lib.stride_tricks.sliding_window_view(mono, nper)[::step]
    for i in range(0, n_seg, batch):
        seg = np.ascontiguousarray(view[i:min(n_seg, i + batch)], dtype=np.float64)
        seg -= np.mean(seg, axis=1, keepdims=True)
        seg *= win
        X = rfft(seg, axis=1)
        acc += np.sum(X.real * X.real + X.imag * X.imag, axis=0)
    acc *= scale / n_seg
    if nper % 2 == 0:
        acc[1:-1] *= 2.0
    else:
        acc[1:] *= 2.0
    return rfftfreq(nper, 1.0 / SR), acc


def psd_32k(x: np.ndarray):
    """Compute a 32768-pt Welch PSD of stereo/mono audio without holding extra copies."""
    mono = _mono_f32(x)
    f, p = _psd(mono, 32768)
    del mono
    return f, p


def _band_db(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return 10 * np.log10(float(np.sum(p[m]) * (f[1] - f[0])) + 1e-20)


def true_peak_db(x: np.ndarray) -> float:
    # Small 5s chunks keep 4x oversampling burst RAM ~6x lower while still using multiple cores
    step = SR * 5
    n = len(x)
    slices = [(max(0, i - 64), min(n, i + step + 64)) for i in range(0, n, step)]

    def _chunk_peak(ab: tuple[int, int]) -> float:
        a, b = ab
        return float(np.max(np.abs(resample_poly(x[a:b], 4, 1, axis=0))))

    if len(slices) > 1 and WORKERS >= 2:
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(slices), 6)) as ex:
            peak = max(ex.map(_chunk_peak, slices))
    else:
        peak = max(_chunk_peak(s) for s in slices)
    return 20 * np.log10(max(peak, 1e-9))


def spectrum_curve_from_psd(f: np.ndarray, p: np.ndarray, lo=20.0, hi=20000.0, n=180):
    df = f[1] - f[0]
    fr = np.geomspace(lo, hi, n)
    # Use log-bin average for wide spans (smooth treble) and interp where bins are finer than df
    ratio = (hi / lo) ** (0.5 / max(1, n - 1))
    vals = np.empty(n, dtype=np.float64)
    for i, fc in enumerate(fr):
        m = (f >= fc / ratio) & (f <= fc * ratio)
        vals[i] = float(np.mean(p[m])) if np.any(m) else float(np.interp(fc, f, p))
    return fr, 10 * np.log10(vals * df + 1e-20)


def spectrum_curve(x: np.ndarray, lo=20.0, hi=20000.0, n=180):
    f, p = psd_32k(x)
    return spectrum_curve_from_psd(f, p, lo, hi, n)


_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _hz_to_note(hz: float) -> str:
    if hz <= 1.0:
        return "—"
    m = int(round(69 + 12 * np.log2(hz / 440.0)))
    return f"{_NOTES[m % 12]}{m // 12 - 1}"


def bass_stats_from_psd(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> dict:
    bass_m = (f >= 16.0) & (f <= 160.0)
    win_m = (f >= lo) & (f <= hi)
    above_m = (f > hi * 1.15) & (f <= 160.0)
    sub_m = (f >= 16.0) & (f < lo * 0.85)
    pb = p[bass_m]; fb = f[bass_m]
    tot = float(np.sum(pb)) + 1e-20
    # Predominant peak & energy-weighted centroid
    pk_hz = float(fb[int(np.argmax(pb))]) if len(fb) else 0.0
    ctr_hz = float(np.sum(fb * pb) / tot)
    # Top 3 distinct frequency peaks (separated by >= 14% in Hz)
    order = np.argsort(pb)[::-1]
    peaks = []
    for idx in order:
        hz = float(fb[idx])
        if all(abs(hz - prev) / max(hz, prev) > 0.14 for prev in peaks):
            peaks.append(hz)
        if len(peaks) >= 3:
            break
    return {
        "peak_hz": round(pk_hz, 1),
        "peak_note": _hz_to_note(pk_hz),
        "centroid_hz": round(ctr_hz, 1),
        "window_pct": round(float(np.sum(p[win_m]) / tot) * 100.0, 1),
        "upper_pct": round(float(np.sum(p[above_m]) / tot) * 100.0, 1),
        "subsonic_pct": round(float(np.sum(p[sub_m]) / tot) * 100.0, 1),
        "top_peaks": [{"hz": round(h, 1), "note": _hz_to_note(h)} for h in peaks],
    }


def bass_comparison(orig: np.ndarray, out: np.ndarray, lo: float, hi: float) -> dict:
    """Summarize before-vs-after bass frequency placement and energy shares for the Response panel."""
    fo, po = psd_32k(orig)
    fa, pa = psd_32k(out)
    return {"before": bass_stats_from_psd(fo, po, lo, hi), "after": bass_stats_from_psd(fa, pa, lo, hi)}


def sub_purity(x: np.ndarray, lo: float, hi: float, wave: str = "sine", octave_2: float = 0.0) -> float:
    """How much of the sub's energy (what a subwoofer low-passed near 100 Hz would play) sits in ONE
    clean tone, frame by frame (400 ms frames). 1.0 = a pure sine; muddy, multi-frequency
    bass scores much lower. For triangle/crunchy/2nd-harmonic waves their intentional harmonics count."""
    mono_full = _mono_f32(x)
    mono = resample_poly(mono_full, 1, 16)
    del mono_full
    fs = SR / 16
    T = 0.4
    W, hop, nfft = int(T * fs), int(0.2 * fs), 8192
    mono = sosfiltfilt(butter(4, [max(8.0, lo * 0.6), 100.0], "band", fs=fs, output="sos"), mono)
    win = np.hanning(W)
    frames = np.lib.stride_tricks.sliding_window_view(mono, W)[::hop]
    n_fr = len(frames)
    if n_fr < 4:
        return 1.0
    f = rfftfreq(nfft, 1 / fs)
    band = (f >= max(8.0, lo * 0.6)) & (f <= 100.0)
    fb = f[band]
    n_band = int(np.sum(band))
    Pb = np.empty((n_fr, n_band), dtype=np.float64)
    batch = 128
    for i in range(0, n_fr, batch):
        j = min(n_fr, i + batch)
        X = rfft(frames[i:j] * win, n=nfft, axis=1)[:, band]
        Pb[i:j] = X.real * X.real + X.imag * X.imag
    total = Pb.sum(axis=1)
    tmax = float(total.max())
    if tmax <= 1e-20:
        return 1.0
    keep = total >= 0.01 * tmax
    pur = np.zeros(len(total))
    for i in np.flatnonzero(keep):
        fp = fb[int(np.argmax(Pb[i]))]
        tol = max(0.12 * fp, 2.2 / T)                 # what a 400 ms Hann frame can resolve
        m = np.abs(fb - fp) <= tol
        if octave_2 > 0.1:
            m |= np.abs(fb - 2 * fp) <= tol * 2
        if wave != "sine":
            for h in (3, 5):
                m |= np.abs(fb - h * fp) <= tol * h
        pur[i] = Pb[i][m].sum() / total[i]
    return float(np.sum(pur[keep] * total[keep]) / np.sum(total[keep]))


def _lp_rms_chunked(x: np.ndarray, sos: np.ndarray, sign_r: float) -> float:
    """Compute RMS of low-passed (L + sign_r*R)*0.5 in 15s chunks (~15 MB peak instead of ~370 MB)."""
    n = len(x)
    step = SR * 15
    pad = SR * 2
    acc = 0.0
    for i in range(0, n, step):
        j = min(n, i + step)
        a, b = max(0, i - pad), min(n, j + pad)
        seg = (x[a:b, 0].astype(np.float64) + sign_r * x[a:b, 1].astype(np.float64)) * 0.5
        y = sosfiltfilt(sos, seg)
        core = y[i - a:j - a]
        acc += float(np.dot(core, core))
    return float(np.sqrt(acc / max(1, n)))


def measure(x: np.ndarray, lo: float, hi: float, xo: float = 120.0, mono_below: float | None = None,
            need_true_peak: bool = True) -> dict:
    ub_lo = hi * 1.2
    sos = butter(2, mono_below or min(xo, 120), "low", fs=SR, output="sos")

    mono = _mono_f32(x)
    f, p = _psd(mono)
    del mono

    ml_rms = _lp_rms_chunked(x, sos, 1.0)
    sl_rms = _lp_rms_chunked(x, sos, -1.0)
    sm_db = 20 * np.log10((sl_rms + 1e-12) / (ml_rms + 1e-12))

    # Single chunked pass for DC offset, clipped samples, and sample peak (zero full-track abs copies)
    n = len(x)
    step = 524_288
    sum_l, sum_r = 0.0, 0.0
    clipped = 0
    peak_val = 0.0
    for i in range(0, n, step):
        c = x[i:min(n, i + step)]
        sum_l += float(np.sum(c[:, 0], dtype=np.float64))
        sum_r += float(np.sum(c[:, 1], dtype=np.float64))
        ac = np.abs(c)
        clipped += int(np.sum(ac >= 0.9995))
        pv = float(np.max(ac))
        if pv > peak_val:
            peak_val = pv
    dc = max(abs(sum_l / max(1, n)), abs(sum_r / max(1, n)))

    tp_db = true_peak_db(x) if need_true_peak else None

    return {
        "sub_db": _band_db(f, p, lo, hi),                     # the window the subwoofer plays
        "upper_db": _band_db(f, p, ub_lo, xo) if ub_lo < xo - 6 else None,   # bass above the window
        "mud_db": _band_db(f, p, 160, 400),
        "mid_db": _band_db(f, p, 400, 4000),
        "high_db": _band_db(f, p, 4000, 12000),
        "subsonic_db": _band_db(f, p, 5, lo * 0.8),
        "side_over_mid_db": sm_db,
        "dc": dc,
        "clipped_samples": clipped,
        "true_peak_db": tp_db,
        "peak_db": 20 * np.log10(peak_val + 1e-9),
    }


# how far the sub window must stand above the bass just over it (harmonics of richer waves allowed)
DOMINANCE_DB = {"sine": 12.0, "triangle": 9.0, "crunch": 6.0}


def inspect(out: np.ndarray, ref: np.ndarray, p: dict, info: dict,
            ref_cache: dict | None = None) -> dict:
    """Compare finished `out` against the re-timed, un-rebassed `ref`."""
    lo, hi = info["range"]
    xo = info["crossover"]
    mono_below = info.get("mono_below")
    amount, limiter_gr_db = p["amount"], info["limiter_gr_db"]
    rk = (len(ref), round(lo, 2), round(hi, 2), round(xo, 2))
    cached_r = ref_cache.get(rk) if ref_cache is not None else None

    # Run sequentially so measure(out), sub_purity(out), and measure(ref) never multiply peak RAM
    o = measure(out, lo, hi, xo, mono_below, True)
    pur = sub_purity(out, lo, hi, p.get("wave", "sine"), float(p.get("octave_2", 0.0)))
    r = cached_r if cached_r is not None else measure(ref, lo, hi, xo, mono_below, False)
    if ref_cache is not None and cached_r is None:
        ref_cache[rk] = r

    checks = []

    def add(key, title, ok, value, need, hint):
        checks.append({"key": key, "title": title, "pass": bool(ok), "value": value,
                       "need": need, "hint": hint})

    add("clipping", "No clipping", o["clipped_samples"] == 0,
        f"{o['clipped_samples']} clipped samples", "0", "lower_ceiling")
    add("true_peak", "True-peak headroom", o["true_peak_db"] <= -0.5,
        f"{o['true_peak_db']:.2f} dBTP", "≤ -0.5 dBTP", "lower_ceiling")
    add("distortion", "Sub undistorted (mains limiter load)", limiter_gr_db <= 6.0,
        f"sub untouched; mains reduced up to {limiter_gr_db:.1f} dB", "≤ 6.0 dB", "less_drive")
    # bass strength is judged relative to the mids (the balance a listener hears)
    need_gain = 1.0 + 3.0 * min(amount, 1.0)
    gain = (o["sub_db"] - o["mid_db"]) - (r["sub_db"] - r["mid_db"])
    balance = o["sub_db"] - o["mid_db"]
    add("bass_target", f"Bass lands in your {lo:.0f}–{hi:.0f} Hz window", gain >= need_gain or balance >= 9.0,
        f"{gain:+.1f} dB vs mids", f"≥ {need_gain:+.1f} dB", "more_bass")
    if o["upper_db"] is not None:
        dom = o["sub_db"] - o["upper_db"]
        need = DOMINANCE_DB.get(p.get("wave", "sine"), 12.0)
        if p.get("octave_2", 0.0) > 0.15:
            need = min(need, 9.0)
        need -= (4.0 if p["upper_bass"] > 0.15 else 0.0)
        add("sub_dominates", "Upper bass doesn't overpower the sub", dom >= need,
            f"sub is {dom:+.1f} dB over {hi * 1.2:.0f}–{xo:.0f} Hz", f"≥ {need:.0f} dB", "less_upper")
    need_p = {"sine": 0.80, "triangle": 0.72, "crunch": 0.65}.get(p.get("wave", "sine"), 0.8)
    if p.get("sustain", 0.0) >= 0.4:
        need_p = min(need_p, 0.72)
    add("clean_tone", "Sub is a clean tone (not muddy)", pur >= need_p,
        f"purity {pur:.2f} (1.00 = pure sine)", f"≥ {need_p:.2f}", "none")
    o["purity"] = pur
    mud = (o["mud_db"] - o["sub_db"]) - (r["mud_db"] - r["sub_db"])
    add("muddiness", "No muddiness (160–400 Hz)", mud <= -0.5 or o["mud_db"] - o["sub_db"] <= -12,
        f"{mud:+.1f} dB mud-to-sub vs original", "≤ -0.5 dB", "less_mud")
    add("subsonic", "No wasted subsonic energy", (o["subsonic_db"] - o["sub_db"]) <= -14,
        f"{o['subsonic_db'] - o['sub_db']:.1f} dB below {lo * 0.8:.0f} Hz", "≤ -14 dB", "raise_hp")
    add("mono_sub", "Sub-bass centred", o["side_over_mid_db"] <= -20,
        f"{o['side_over_mid_db']:.1f} dB side/mid", "≤ -20 dB", "none")
    mid_drop = o["mid_db"] - r["mid_db"]
    add("vocals", "Vocals & instruments not buried", mid_drop >= -6.0,
        f"{mid_drop:+.1f} dB mids vs original", "≥ -6.0 dB", "less_bass")
    hi_tilt = (o["high_db"] - o["mid_db"]) - (r["high_db"] - r["mid_db"])
    add("clarity", "Highs stay crisp, no harshness", -3.0 <= hi_tilt <= 2.0,
        f"{hi_tilt:+.1f} dB highs vs mids", "-3 … +2 dB", "none")
    add("dc", "No DC offset", o["dc"] < 0.002, f"{o['dc']:.4f}", "< 0.002", "none")
    return {"passed": all(c["pass"] for c in checks), "checks": checks, "out": o, "ref": r}
