"""Audio I/O (via ffmpeg) and the rebass signal chain (numpy/scipy)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import wave

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, find_peaks, medfilt, resample_poly, sosfiltfilt

SR = 44100
WORKERS = max(1, min(os.cpu_count() or 4, 12))


class AudioError(RuntimeError):
    pass


def ffmpeg_path() -> str:
    p = shutil.which("ffmpeg")
    if not p:
        raise AudioError("ffmpeg was not found. Install it (see README) and restart.")
    return p


# ----------------------------------------------------------------------------- I/O
def decode(path: str, speed: float = 1.0, pitch_semitones: float = 0.0) -> np.ndarray:
    """Decode any audio file to float32 stereo @44.1k, optionally re-timed.

    speed is tape-style (tempo and pitch move together); pitch_semitones is an extra
    pitch-only shift that keeps tempo.  Implemented as resample (asetrate) + atempo.
    """
    pitch_ratio = speed * 2.0 ** (pitch_semitones / 12.0)
    tempo_fix = speed / pitch_ratio              # = 2**(-semis/12)
    chain = [f"aresample={SR}", "aformat=channel_layouts=stereo"]
    if abs(pitch_ratio - 1.0) > 1e-4:
        chain += [f"asetrate={int(round(SR * pitch_ratio))}", f"aresample={SR}"]
    if abs(tempo_fix - 1.0) > 1e-4:
        t = tempo_fix
        while t < 0.5:
            chain.append("atempo=0.5"); t /= 0.5
        while t > 2.0:
            chain.append("atempo=2.0"); t /= 2.0
        chain.append(f"atempo={t:.6f}")
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-threads", "0", "-i", path, "-vn", "-af", ",".join(chain),
           "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise AudioError("Could not read that audio file: " + r.stderr.decode(errors="replace")[:300])
    a = np.frombuffer(r.stdout, dtype="<f4")
    a = a[: len(a) // 2 * 2].reshape(-1, 2).astype(np.float32)
    if len(a) < SR // 2:
        raise AudioError("Audio is too short (under half a second).")
    return a


def to_pcm16(x: np.ndarray, dither: bool = True, seed: int = 1) -> np.ndarray:
    y = x * 32767.0
    if dither:
        rng = np.random.default_rng(seed)
        y = y + (rng.random(y.shape, dtype=np.float32) - rng.random(y.shape, dtype=np.float32))
    return np.clip(np.rint(y), -32768, 32767).astype("<i2")


def write_audio(path: str, pcm16: np.ndarray, fmt: str) -> None:
    """Write 16-bit stereo audio as wav / flac / mp3."""
    if fmt == "wav":
        with wave.open(path, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes(pcm16.tobytes())
        return
    codec = {"flac": ["-c:a", "flac", "-sample_fmt", "s16"],
             "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"]}.get(fmt)
    if codec is None:
        raise AudioError(f"Unsupported output format: {fmt}")
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-y", "-threads", "0",
           "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-", *codec, path]
    r = subprocess.run(cmd, input=pcm16.tobytes(), capture_output=True)
    if r.returncode != 0:
        raise AudioError("Encoding failed: " + r.stderr.decode(errors="replace")[:300])


# ----------------------------------------------------------------------------- filters
def _sosfiltfilt_mt(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-phase SOS filter; splits stereo channels across threads for long tracks."""
    if x.ndim == 2 and x.shape[1] == 2 and len(x) > SR * 5 and WORKERS >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(sosfiltfilt, sos, x[:, 0])
            f1 = ex.submit(sosfiltfilt, sos, x[:, 1])
            return np.column_stack((f0.result(), f1.result()))
    return sosfiltfilt(sos, x, axis=0)


def _lp(x, fc, order=2):
    return _sosfiltfilt_mt(butter(order, fc, "low", fs=SR, output="sos"), x)


def _hp(x, fc, order=2):
    return _sosfiltfilt_mt(butter(order, fc, "high", fs=SR, output="sos"), x)


def _peaking_sos(f0, gain_db, q):
    a = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / SR
    al = np.sin(w0) / (2 * q)
    b = np.array([1 + al * a, -2 * np.cos(w0), 1 - al * a])
    d = np.array([1 + al / a, -2 * np.cos(w0), 1 - al / a])
    return np.concatenate([b / d[0], d / d[0]])[None, :]


def _peak_zero_phase(x, f0, gain_db, q):
    """Zero-phase peaking EQ (filtfilt, so half the dB is requested per pass)."""
    if abs(gain_db) < 0.01:
        return x
    return _sosfiltfilt_mt(_peaking_sos(f0, gain_db / 2.0, q), x)


def lookahead_limiter(x: np.ndarray, ceiling: float, look_ms: float = 12.0):
    """Smooth look-ahead peak limiter. Returns (limited, max_gain_reduction_db)."""
    peak = np.max(np.abs(x), axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9)).astype(np.float32)
    n = max(3, int(SR * look_ms / 1000.0))
    g = minimum_filter1d(need, size=2 * n + 1, mode="nearest")
    g = uniform_filter1d(g, size=n | 1, mode="nearest")
    out = x * g[:, None]
    gr = -20 * np.log10(max(float(g.min()), 1e-6))
    return out, float(gr)


# ----------------------------------------------------------------------------- rebass
def crossover_hz(p: dict) -> float:
    return float(min(220.0, max(120.0, 1.4 * p["high_hz"])))


def sub_range(p: dict) -> tuple[float, float]:
    """(lowest, highest) note the subwoofer should play."""
    return float(p["low_hz"]), float(p["high_hz"])


# ----------------------------------------------------------------------------- pure-sine resynthesis
DEC = 16                         # tracker runs at SR/16 = 2756 Hz: plenty for bass, and fast


def track_pitch(xb: np.ndarray, xd: np.ndarray | None = None):
    """Frame-wise fundamental of a band-limited bass signal (McLeod normalised autocorrelation).
    Returns (frame_times_s, f0_hz, voiced) with ~4.7 ms hop and 120 ms frames."""
    if xd is None:
        xd = resample_poly(xb, 1, DEC)
    fs = SR / DEC
    W, hop = int(0.12 * fs), max(1, int(0.005 * fs))
    n_fr = (len(xd) - W) // hop + 1
    if n_fr < 8:
        return np.zeros(0), np.zeros(0), np.zeros(0, bool)
    tmin, tmax = int(fs / 180), int(fs / 19)
    view = np.lib.stride_tricks.sliding_window_view(xd, W)[::hop]
    rms_all = np.sqrt(np.mean(xd ** 2)) + 1e-12
    tau = np.arange(W)

    def _chunk(c0: int, c1: int):
        fr = np.ascontiguousarray(view[c0:c1])
        m = len(fr)
        F = rfft(fr, n=1024, axis=1)
        ac = irfft(F * np.conj(F), n=1024, axis=1)[:, :W]
        cs = np.concatenate([np.zeros((m, 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
        mm = cs[:, W - tau] + cs[:, -1:] - cs[:, tau]
        nsdf = 2 * ac / (mm + 1e-12)
        v = nsdf[:, tmin - 1:tmax + 2]
        loc = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > 0.3)
        vm = np.where(loc, v[:, 1:-1], -1.0)
        best = vm.max(axis=1)
        first = np.argmax(loc & (vm >= 0.9 * best[:, None]), axis=1)         # first key maximum
        j = first + 1
        rows = np.arange(m)
        a_, b_, c_ = v[rows, j - 1], v[rows, j], v[rows, j + 1]
        den = a_ - 2 * b_ + c_
        shift = np.where(np.abs(den) > 1e-12, 0.5 * (a_ - c_) / den, 0.0)
        lag = (tmin - 1) + j + np.clip(shift, -1, 1)
        energy = np.sqrt(np.mean(fr ** 2, axis=1))
        return c0, c1, fs / np.maximum(lag, 1), (best > 0.6) & (energy > 0.02 * rms_all * 3)

    f0, voiced = np.zeros(n_fr), np.zeros(n_fr, bool)
    chunk_sz = max(512, min(4000, (n_fr + WORKERS - 1) // WORKERS))
    ranges = [(c0, min(n_fr, c0 + chunk_sz)) for c0 in range(0, n_fr, chunk_sz)]
    if len(ranges) > 1 and WORKERS >= 2:
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(ranges))) as ex:
            for c0, c1, cf0, cv in ex.map(lambda r: _chunk(*r), ranges):
                f0[c0:c1], voiced[c0:c1] = cf0, cv
    else:
        for c0, c1 in ranges:
            _, _, f0[c0:c1], voiced[c0:c1] = _chunk(c0, c1)
    times = (np.arange(n_fr) * hop + W / 2) / fs
    return times, f0, voiced


def fold_frequencies(f0: np.ndarray, voiced: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Move each tracked note into the window [lo, hi] by whole octaves (up or down). The highest
    image at or under `hi` is the default; while a note is continuing, stay on the image nearest
    the previous one so glides don't jump octaves. Unvoiced frames hold the last pitch."""
    n = len(f0)
    out = np.zeros(n)
    octs = 2.0 ** np.arange(-5, 4)
    lo_c, hi_c = lo * 0.96, hi * 1.04
    prev, prev_voiced = 0.0, False
    for i in range(n):
        if not voiced[i]:
            out[i] = prev
            prev_voiced = False
            continue
        cand = f0[i] * octs
        inside = cand[(cand >= lo_c) & (cand <= hi_c)]
        if len(inside) == 0:                                       # window under an octave: nearest edge
            ctr = np.sqrt(lo * hi)
            inside = cand[[int(np.argmin(np.abs(np.log(cand / ctr))))]]
        if prev_voiced and prev > 0:
            f = inside[int(np.argmin(np.abs(np.log(inside / prev))))]
        else:
            f = inside.max()
        out[i] = f
        prev, prev_voiced = f, True
    # back-fill before the first note
    nz = np.flatnonzero(out > 0)
    if len(nz):
        out[:nz[0]] = out[nz[0]]
    return out


def _render_osc_mt(phase: np.ndarray, env_full: np.ndarray, wave_shape: str,
                   octave_2: float = 0.0) -> np.ndarray:
    """Evaluate sin/triangle/crunch oscillator (+ optional +1 octave 2nd harmonic) across threads."""
    n = len(phase)
    out = np.empty(n, dtype=np.float64)
    h2 = 0.35 * max(0.0, float(octave_2))
    norm = 1.0 / (1.0 + h2)

    def _chunk(a: int, b: int):
        ph = phase[a:b]
        s = np.sin(ph)
        if wave_shape == "triangle":
            s = (2.0 / np.pi) * np.arcsin(s)
        elif wave_shape == "crunch":
            s = np.tanh(3.0 * s) / np.tanh(3.0)
        if h2 > 1e-4:
            s = (s + h2 * np.sin(2.0 * ph)) * norm
        out[a:b] = s * env_full[a:b]

    if n > SR * 10 and WORKERS >= 2:
        step = (n + WORKERS - 1) // WORKERS
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(lambda a: _chunk(a, min(n, a + step)), range(0, n, step)))
    else:
        _chunk(0, n)
    return out


def _apply_punch(fs_f: np.ndarray, env_d: np.ndarray, fs_d: float, punch: float) -> np.ndarray:
    """Add a brief, phase-continuous 808 pitch-drop sweep on bass note attacks."""
    if punch <= 0.01 or len(env_d) < 16:
        return fs_f
    d = np.maximum(0.0, np.diff(env_d, prepend=env_d[0]))
    ref = float(np.percentile(d, 99))
    if ref <= 1e-9:
        return fs_f
    peaks, _ = find_peaks(d, height=0.22 * ref, distance=max(2, int(0.11 * fs_d)))
    if len(peaks) == 0:
        return fs_f
    n = len(fs_f)
    tau = 0.026
    L = int(0.11 * SR)
    kernel = 0.85 * punch * np.exp(-np.arange(L, dtype=np.float64) / (tau * SR))
    mult = np.ones(n, dtype=np.float64)
    for pk in peaks:
        i0 = int(round(pk * DEC))
        if i0 >= n:
            continue
        m = min(L, n - i0)
        mult[i0:i0 + m] = np.maximum(mult[i0:i0 + m], 1.0 + kernel[:m])
    return fs_f * mult


def _add_poly_tails(out: np.ndarray, phase: np.ndarray, fs_f: np.ndarray,
                    env_full: np.ndarray, sustain: float) -> np.ndarray:
    """True polyphonic 808 tails: when pitch jumps to a new note while the previous note is
    still ringing, let the old note decay smoothly at its own pitch and phase."""
    if sustain < 0.25 or len(out) < SR // 2:
        return out
    hop = int(0.020 * SR)
    f_sub = fs_f[::hop]
    e_sub = env_full[::hop]
    e_ref = float(np.percentile(e_sub, 95)) + 1e-9
    ratio = np.abs(np.log2(np.maximum(f_sub[1:], 1.0) / np.maximum(f_sub[:-1], 1.0)))
    jumps = np.flatnonzero((ratio > 0.12) & (e_sub[:-1] > 0.20 * e_ref))
    if len(jumps) == 0:
        return out
    tau = 0.26 * sustain
    L_max = int(3.0 * tau * SR)
    n = len(out)
    res = out.copy()
    last_i = -hop * 5
    for j in jumps:
        idx = int(j) * hop
        if idx - last_i < int(0.12 * SR) or idx < 4:
            continue
        last_i = idx
        f_old = float(fs_f[idx - 1])
        A = float(env_full[idx - 1]) * 0.55
        ph0 = float(phase[idx - 1])
        L = min(L_max, n - idx)
        if L < 32 or f_old < 14.0:
            continue
        t = np.arange(1, L + 1, dtype=np.float64) / SR
        fade_in = np.minimum(1.0, t / 0.008)
        res[idx:idx + L] += A * fade_in * np.exp(-t / tau) * np.sin(2.0 * np.pi * f_old * t + ph0)
    return res


def resynth_bass(mono_low: np.ndarray, lo: float, hi: float, sustain: float, wave: str,
                 cache: dict | None = None, punch: float = 0.0, leveling: float = 0.4,
                 glide_ms: float = 4.0, octave_2: float = 0.0) -> np.ndarray:
    """Pure-oscillator bass: track the dominant bass note and its loudness, then play a
    continuous-phase oscillator at the folded pitch. The waveform is exactly a sine (or the
    chosen shape) whatever the source was doing."""
    key = ("synth", len(mono_low), round(lo, 2), round(hi, 2), round(sustain, 2), wave,
           round(punch, 2), round(leveling, 2), round(glide_ms, 1), round(octave_2, 2))
    if cache is not None and key in cache:
        return cache[key]
    n = len(mono_low)
    trk_key = ("track", len(mono_low))
    if cache is not None and trk_key in cache:
        xd, times, f0, voiced = cache[trk_key]
    else:
        xb = sosfiltfilt(butter(2, [20, 175], "band", fs=SR, output="sos"), mono_low)
        xd = resample_poly(xb, 1, DEC)
        times, f0, voiced = track_pitch(xb, xd=xd)
        if cache is not None:
            cache[trk_key] = (xd, times, f0, voiced)
    if len(times) < 8 or not voiced.any():
        return np.zeros(n)
    ff = fold_frequencies(f0, voiced, lo, hi)
    ff = np.exp(medfilt(np.log(np.maximum(ff, 1e-3)), 5))
    t_s = np.arange(n, dtype=np.float64) / SR
    fs_f = np.exp(np.interp(t_s, times, np.log(ff)))               # smooth log-frequency path
    glide_fc = float(np.clip(160.0 / max(glide_ms, 1.0), 1.0, 80.0))
    fs_f = _lp(fs_f, glide_fc, order=1)                            # 4 ms default; up to 200 ms portamento
    # amplitude: peak envelope of the band, with a controllable release (note overlap)
    fs = SR / DEC
    env = maximum_filter1d(np.abs(xd), size=max(3, int(0.030 * fs)))
    env = uniform_filter1d(env, size=max(3, int(0.012 * fs)))
    if punch > 0.01:
        fs_f = _apply_punch(fs_f, env, fs, punch)
    phase = np.cumsum(fs_f) * (2 * np.pi / SR)
    T = 0.025 + 0.35 * sustain                                      # seconds, release time constant
    tt = np.arange(len(env)) / fs
    logenv = np.log(np.maximum(env, 1e-9)) + tt / T
    env = np.exp(np.maximum.accumulate(logenv) - tt / T)
    floor = 0.04 * float(np.percentile(env, 99)) + 1e-12
    # smooth envelope leveling: tame transient kick spikes (0 = natural, 0.4 = balanced, 1.0 = SPL constant)
    if leveling > 0.01:
        active = env[env > floor]
        if len(active) > 16:
            pct = float(np.clip(99.0 - 35.0 * leveling, 40.0, 99.0))
            cap = float(np.percentile(active, pct)) + 1e-12
            env = cap * np.tanh(env / cap)
            if leveling > 0.6:
                k = 0.45 * (leveling - 0.6) / 0.4
                env = (env / (cap + 1e-12)) ** (1.0 - k) * cap
            env = uniform_filter1d(env, size=max(3, int(0.012 * fs)))
    env = env * np.clip(env / floor, 0.0, 1.0)                      # soft gate: no hum between notes
    env_full = np.interp(t_s, np.arange(len(env)) / fs, env)
    out = _render_osc_mt(phase, env_full, wave, octave_2=octave_2)
    if sustain >= 0.25:
        out = _add_poly_tails(out, phase, fs_f, env_full, sustain)
    if wave != "sine":
        out = _lp(out, min(4.0 * hi, 320.0), order=2)
    if cache is not None:
        for kk in [c for c in cache if c[0] == "synth"]:
            del cache[kk]
        cache[key] = out
    return out


def _sub_safe_limit(bass: np.ndarray, high: np.ndarray, ceil: float, look_ms: float = 12.0):
    """Limiter that never touches the sub: the mains (`high`) are turned down just enough that
    bass + high stays under the ceiling. Returns (output, max mains gain reduction in dB)."""
    b = bass.astype(np.float32)[:, None]
    h = high.astype(np.float32, copy=False)
    c = np.float32(ceil)
    y = b + h
    over = (y > c) | (y < -c)
    if not over.any():
        return y, 0.0
    rows = np.flatnonzero(over.any(axis=1))
    br = b[rows]
    hr = h[rows]
    ovr = over[rows]
    with np.errstate(divide="ignore", invalid="ignore"):
        gmax = np.where(hr > 0, (c - br) / hr, (c + br) / -hr)
    gmax = np.clip(np.where(ovr & np.isfinite(gmax), gmax, np.float32(1.0)), np.float32(0.0), np.float32(1.0))
    need = np.ones(len(bass), dtype=np.float32)
    need[rows] = gmax.min(axis=1)
    n = max(3, int(SR * look_ms / 1000.0))
    g = uniform_filter1d(minimum_filter1d(need, size=2 * n + 1, mode="nearest"), size=n | 1, mode="nearest")
    out = b + h * g[:, None]
    return out, float(-20 * np.log10(max(float(g.min()), 1e-6)))


def rebass(ref: np.ndarray, p: dict, cache: dict | None = None) -> tuple[np.ndarray, dict]:
    """Rebuild the low end of `ref` (float32 stereo). Returns (processed, info)."""
    x = ref.astype(np.float64)
    lo, hi = sub_range(p)
    xo = crossover_hz(p)
    amount = float(p["amount"])
    hp_hz = max(float(p["subsonic_hz"]), 0.85 * lo)
    mud_db = float(p["mud_cut_db"])
    upper_amt = float(p["upper_bass"])
    rms = lambda a: float(np.sqrt(np.mean(a * a))) + 1e-12

    def _get_mono_low():
        k = ("mono_low", len(ref), round(xo, 2))
        if cache is not None and k in cache:
            return cache[k]
        ml = _lp(x, xo).mean(axis=1)
        if cache is not None:
            cache[k] = ml
        return ml

    def _get_mids_rms():
        k = ("mids_rms", len(ref))
        if cache is not None and k in cache:
            return cache[k]
        r = rms(_hp(_lp(x.mean(axis=1), 4000), 150))
        if cache is not None:
            cache[k] = r
        return r

    def _get_hi_band():
        kh = ("high", len(ref), round(xo, 2))
        if cache is not None and kh in cache:
            high = cache[kh]
        else:
            high = _hp(x, xo, order=4)                        # mains: steep high-pass, ~-28 dB at 80 Hz
            if cache is not None:
                cache[kh] = high
        km = ("hi_band", len(ref), round(xo, 2), round(mud_db, 2))
        if cache is not None and km in cache:
            return cache[km]
        hb = _peak_zero_phase(high, 250.0, -mud_db, 0.8)
        ph = float(np.percentile(np.max(np.abs(hb), axis=1), 99.9)) + 1e-9
        if cache is not None:
            for kk in [c for c in cache if c[0] == "hi_band"]:
                del cache[kk]
            cache[km] = (hb, ph)
        return hb, ph

    def _build_sub():
        mono_low = _get_mono_low()
        fold = resynth_bass(
            mono_low, lo, hi, float(p["sustain"]), p["wave"], cache,
            punch=float(p.get("punch", 0.0)),
            leveling=float(p.get("leveling", 0.4)),
            glide_ms=float(p.get("glide_ms", 4.0)),
            octave_2=float(p.get("octave_2", 0.0)),
        )
        return mono_low, fold

    if len(ref) > SR * 5 and WORKERS >= 2:
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_sub = ex.submit(_build_sub)
            f_mids = ex.submit(_get_mids_rms)
            f_hi = ex.submit(_get_hi_band)
            mono_low, fold = f_sub.result()
            mids_r = f_mids.result()
            hi_band, ph = f_hi.result()
    else:
        mono_low, fold = _build_sub()
        mids_r = _get_mids_rms()
        hi_band, ph = _get_hi_band()

    # level the sub against the music (not against the old bass), so it is always the dominant low end
    g = np.clip(10 ** ((3.0 + 9.0 * amount) / 20) * mids_r / rms(fold), 0.1, 6.0)
    bass = fold * g
    if upper_amt > 0.0:
        upper = mono_low - _lp(mono_low, hi * 1.15)           # original bass above the window
        bass = bass + upper_amt * upper * g * 0.5
    bass = _hp(bass, hp_hz, order=4)                          # nothing below the lowest note

    ceil = 10 ** (p["ceiling_db"] / 20.0)
    bp = float(np.max(np.abs(bass))) + 1e-9
    sc = ceil * 10 ** (p["loud_db"] / 20.0) / (bp + 0.7 * ph) # static gain: room for sub AND mains
    bass_s = bass * sc
    hi_s = (hi_band * sc).astype(np.float32)
    bp = float(np.max(np.abs(bass_s))) + 1e-9
    if bp > 0.95 * ceil:                                      # the sub itself is never limited
        k = 0.95 * ceil / bp
        bass_s = bass_s * k
        hi_s = hi_s * np.float32(k)
    y, gr = _sub_safe_limit(bass_s, hi_s, ceil)
    return y, {"limiter_gr_db": gr, "subsonic_hz": hp_hz, "range": (lo, hi), "crossover": xo,
               "mono_below": xo}
