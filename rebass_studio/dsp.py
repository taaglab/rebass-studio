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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    buf = bytearray()
    while True:
        chunk = proc.stdout.read(1 << 20)
        if not chunk:
            break
        buf.extend(chunk)
    proc.stdout.close()
    err = proc.stderr.read()
    proc.stderr.close()
    rc = proc.wait()
    if rc != 0 or not buf:
        raise AudioError("Could not read that audio file: " + err.decode(errors="replace")[:300])
    n_floats = (len(buf) // 8) * 2
    a = np.frombuffer(buf, dtype="<f4", count=n_floats).reshape(-1, 2)
    if a.dtype != np.dtype(np.float32):
        a = a.astype(np.float32)
    if len(a) < SR // 2:
        raise AudioError("Audio is too short (under half a second).")
    return a


def to_pcm16(x: np.ndarray, dither: bool = True, seed: int = 1) -> np.ndarray:
    n = len(x)
    out = np.empty(x.shape, dtype="<i2")
    rng = np.random.default_rng(seed) if dither else None
    step = 1_000_000
    for i in range(0, n, step):
        j = min(n, i + step)
        y = x[i:j].astype(np.float32, copy=True)
        y *= np.float32(32767.0)
        if rng is not None:
            y += rng.random(y.shape, dtype=np.float32)
            y -= rng.random(y.shape, dtype=np.float32)
        np.rint(y, out=y)
        np.clip(y, np.float32(-32768.0), np.float32(32767.0), out=y)
        out[i:j] = y.astype("<i2")
    return out


def write_audio(path: str, pcm16: np.ndarray, fmt: str) -> None:
    """Write 16-bit stereo audio as wav / flac / mp3 without duplicating the PCM buffer."""
    mv = memoryview(np.ascontiguousarray(pcm16)).cast("B")
    chunk = 4 * 1024 * 1024
    if fmt == "wav":
        with wave.open(path, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
            for i in range(0, len(mv), chunk):
                w.writeframesraw(mv[i:i + chunk])
        return
    codec = {"flac": ["-c:a", "flac", "-sample_fmt", "s16"],
             "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"]}.get(fmt)
    if codec is None:
        raise AudioError(f"Unsupported output format: {fmt}")
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-y", "-threads", "0",
           "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-", *codec, path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        for i in range(0, len(mv), chunk):
            proc.stdin.write(mv[i:i + chunk])
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
    err = proc.stderr.read()
    proc.stderr.close()
    rc = proc.wait()
    if rc != 0:
        raise AudioError("Encoding failed: " + err.decode(errors="replace")[:300])


# ----------------------------------------------------------------------------- filters
def _mono_f64(x: np.ndarray) -> np.ndarray:
    """Stereo -> mono float64 in small chunks to avoid allocating a stereo float64 copy."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    step = 524_288
    for i in range(0, n, step):
        j = min(n, i + step)
        out[i:j] = (x[i:j, 0].astype(np.float64) + x[i:j, 1].astype(np.float64)) * 0.5
    return out


def _sosfiltfilt_mt(sos: np.ndarray, x: np.ndarray, out_dtype=None,
                    pad_s: float = 2.0, sos2: np.ndarray | None = None) -> np.ndarray:
    """Zero-phase SOS filter in overlapping 15s chunks.
    Uses float64 internally for IIR stability while keeping scratch RAM ~20 MB/thread instead of
    ~370 MB/channel, and supports an optional second cascaded SOS stage (`sos2`) with zero extra
    full-track intermediate array."""
    n = len(x)
    dt = np.dtype(out_dtype) if out_dtype is not None else np.result_type(x.dtype, np.float64)
    step = SR * 15
    pad = int(SR * pad_s)

    def _run_1d(arr: np.ndarray) -> np.ndarray:
        seg = arr if arr.dtype == np.float64 else arr.astype(np.float64)
        y = sosfiltfilt(sos, seg)
        if sos2 is not None:
            y = sosfiltfilt(sos2, y)
        return y

    if n <= step + 2 * pad:
        if x.ndim == 2 and x.shape[1] == 2:
            out = np.empty(x.shape, dtype=dt)
            for ch in (0, 1):
                y = _run_1d(x[:, ch])
                out[:, ch] = y.astype(dt, copy=False) if y.dtype != dt else y
            return out
        y = _run_1d(x)
        return y.astype(dt, copy=False) if y.dtype != dt else y

    out = np.empty(x.shape, dtype=dt)
    ranges = [(i, min(n, i + step)) for i in range(0, n, step)]

    if x.ndim == 2 and x.shape[1] == 2:
        tasks = [(ch, i, j) for ch in (0, 1) for i, j in ranges]

        def _do_stereo(t: tuple[int, int, int]):
            ch, i, j = t
            a, b = max(0, i - pad), min(n, j + pad)
            y = _run_1d(x[a:b, ch])
            core = y[i - a:j - a]
            out[i:j, ch] = core.astype(dt, copy=False) if core.dtype != dt else core

        if WORKERS >= 2 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(WORKERS, len(tasks), 4)) as ex:
                list(ex.map(_do_stereo, tasks))
        else:
            for t in tasks:
                _do_stereo(t)
        return out

    def _do_mono(ij: tuple[int, int]):
        i, j = ij
        a, b = max(0, i - pad), min(n, j + pad)
        y = _run_1d(x[a:b])
        core = y[i - a:j - a]
        out[i:j] = core.astype(dt, copy=False) if core.dtype != dt else core

    if WORKERS >= 2 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(ranges), 4)) as ex:
            list(ex.map(_do_mono, ranges))
    else:
        for ij in ranges:
            _do_mono(ij)
    return out


def _lp(x, fc, order=2, out_dtype=None, pad_s: float = 2.0):
    return _sosfiltfilt_mt(butter(order, fc, "low", fs=SR, output="sos"), x, out_dtype=out_dtype, pad_s=pad_s)


def _hp(x, fc, order=2, out_dtype=None, pad_s: float = 2.0):
    return _sosfiltfilt_mt(butter(order, fc, "high", fs=SR, output="sos"), x, out_dtype=out_dtype, pad_s=pad_s)


def _peaking_sos(f0, gain_db, q):
    a = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / SR
    al = np.sin(w0) / (2 * q)
    b = np.array([1 + al * a, -2 * np.cos(w0), 1 - al * a])
    d = np.array([1 + al / a, -2 * np.cos(w0), 1 - al / a])
    return np.concatenate([b / d[0], d / d[0]])[None, :]


def _peak_zero_phase(x, f0, gain_db, q, out_dtype=None):
    """Zero-phase peaking EQ (filtfilt, so half the dB is requested per pass)."""
    if abs(gain_db) < 0.01:
        return x.astype(out_dtype, copy=False) if out_dtype is not None else x
    return _sosfiltfilt_mt(_peaking_sos(f0, gain_db / 2.0, q), x, out_dtype=out_dtype)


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


def track_pitch(xb: np.ndarray | None, xd: np.ndarray | None = None):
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
        fr = np.ascontiguousarray(view[c0:c1], dtype=np.float32)
        m = len(fr)
        F = rfft(fr, n=1024, axis=1)
        ac = irfft((F.real * F.real + F.imag * F.imag), n=1024, axis=1)[:, :W]
        del F
        fr2 = fr * fr
        cs = np.empty((m, W + 1), dtype=np.float32)
        cs[:, 0] = 0.0
        np.cumsum(fr2, axis=1, out=cs[:, 1:])
        mm = cs[:, W - tau] + cs[:, -1:] - cs[:, tau]
        nsdf = (2.0 * ac) / (mm + np.float32(1e-12))
        v = nsdf[:, tmin - 1:tmax + 2]
        loc = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > 0.3)
        vm = np.where(loc, v[:, 1:-1], np.float32(-1.0))
        best = vm.max(axis=1)
        first = np.argmax(loc & (vm >= np.float32(0.9) * best[:, None]), axis=1)   # first key maximum
        j = first + 1
        rows = np.arange(m)
        a_, b_, c_ = v[rows, j - 1], v[rows, j], v[rows, j + 1]
        den = a_ - 2.0 * b_ + c_
        shift = np.where(np.abs(den) > 1e-12, 0.5 * (a_ - c_) / den, 0.0)
        lag = (tmin - 1) + j + np.clip(shift, -1.0, 1.0)
        energy = np.sqrt(np.mean(fr2, axis=1, dtype=np.float64))
        return c0, c1, fs / np.maximum(lag, 1.0), (best > 0.6) & (energy > 0.02 * rms_all * 3)

    f0, voiced = np.zeros(n_fr), np.zeros(n_fr, bool)
    chunk_sz = 512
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


def _render_osc_mt(phase: np.ndarray, env_t: np.ndarray, env_d: np.ndarray, wave_shape: str,
                   octave_2: float = 0.0) -> np.ndarray:
    """Evaluate sin/triangle/crunch oscillator (+ optional +1 octave 2nd harmonic) across threads,
    interpolating the decimated envelope per sub-chunk to avoid a full-length float64 envelope copy."""
    n = len(phase)
    out = np.empty(n, dtype=np.float32)
    h2 = 0.35 * max(0.0, float(octave_2))
    norm = 1.0 / (1.0 + h2)
    sub_step = 262_144

    def _chunk(a: int, b: int):
        for c0 in range(a, b, sub_step):
            c1 = min(b, c0 + sub_step)
            ph = phase[c0:c1]
            s = np.sin(ph)
            if wave_shape == "triangle":
                s = (2.0 / np.pi) * np.arcsin(s)
            elif wave_shape == "crunch":
                s = np.tanh(3.0 * s) / np.tanh(3.0)
            if h2 > 1e-4:
                s = (s + h2 * np.sin(2.0 * ph)) * norm
            tc = np.arange(c0, c1, dtype=np.float64) * (1.0 / SR)
            s *= np.interp(tc, env_t, env_d)
            out[c0:c1] = s.astype(np.float32)

    if n > SR * 10 and WORKERS >= 2:
        step = (n + WORKERS - 1) // WORKERS
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(lambda a: _chunk(a, min(n, a + step)), range(0, n, step)))
    else:
        _chunk(0, n)
    return out


def _apply_punch_inplace(fs_f: np.ndarray, env_d: np.ndarray, fs_d: float, punch: float) -> None:
    """Add a brief, phase-continuous 808 pitch-drop sweep on bass note attacks (in-place)."""
    if punch <= 0.01 or len(env_d) < 16:
        return
    d = np.maximum(0.0, np.diff(env_d, prepend=env_d[0]))
    ref = float(np.percentile(d, 99))
    if ref <= 1e-9:
        return
    peaks, _ = find_peaks(d, height=0.22 * ref, distance=max(2, int(0.11 * fs_d)))
    if len(peaks) == 0:
        return
    n = len(fs_f)
    tau = 0.026
    L = int(0.11 * SR)
    kernel = 1.0 + 0.85 * punch * np.exp(-np.arange(L, dtype=np.float64) / (tau * SR))
    # Process in 524k-sample chunks so overlapping kernels are merged accurately with ~4 MB scratch
    p_starts = np.round(peaks * DEC).astype(np.int64)
    step = 524_288
    p_idx = 0
    n_pk = len(p_starts)
    for a in range(0, n, step):
        b = min(n, a + step)
        while p_idx < n_pk and p_starts[p_idx] + L <= a:
            p_idx += 1
        k = p_idx
        if k >= n_pk or p_starts[k] >= b:
            continue
        mult = np.ones(b - a, dtype=np.float64)
        while k < n_pk and p_starts[k] < b:
            i0 = int(p_starts[k])
            s0 = max(a, i0)
            s1 = min(b, i0 + L)
            if s1 > s0:
                mult[s0 - a:s1 - a] = np.maximum(mult[s0 - a:s1 - a], kernel[s0 - i0:s1 - i0])
            k += 1
        fs_f[a:b] *= mult


def _find_poly_events(fs_f: np.ndarray, env_t: np.ndarray, env_d: np.ndarray,
                      sustain: float) -> list[tuple[int, float, float]]:
    """Locate pitch jumps for polyphonic 808 tails before `fs_f` is turned into `phase` in-place."""
    if sustain < 0.25 or len(fs_f) < SR // 2:
        return []
    hop = int(0.020 * SR)
    f_sub = fs_f[::hop]
    e_sub = np.interp(np.arange(len(f_sub), dtype=np.float64) * (hop / SR), env_t, env_d)
    e_ref = float(np.percentile(e_sub, 95)) + 1e-9
    ratio = np.abs(np.log2(np.maximum(f_sub[1:], 1.0) / np.maximum(f_sub[:-1], 1.0)))
    jumps = np.flatnonzero((ratio > 0.12) & (e_sub[:-1] > 0.20 * e_ref))
    if len(jumps) == 0:
        return []
    events: list[tuple[int, float, float]] = []
    last_i = -hop * 5
    for j in jumps:
        idx = int(j) * hop
        if idx - last_i < int(0.12 * SR) or idx < 4:
            continue
        last_i = idx
        f_old = float(fs_f[idx - 1])
        if f_old < 14.0:
            continue
        A = float(np.interp((idx - 1) / SR, env_t, env_d)) * 0.55
        events.append((idx, f_old, A))
    return events


def _add_poly_tails_inplace(out: np.ndarray, phase: np.ndarray,
                            events: list[tuple[int, float, float]], sustain: float) -> None:
    """Add decaying polyphonic 808 tails directly into `out`."""
    if not events:
        return
    tau = 0.26 * sustain
    L_max = int(3.0 * tau * SR)
    n = len(out)
    for idx, f_old, A in events:
        L = min(L_max, n - idx)
        if L < 32:
            continue
        ph0 = float(phase[idx - 1])
        t = np.arange(1, L + 1, dtype=np.float64) * (1.0 / SR)
        fade_in = np.minimum(1.0, t / 0.008)
        tail = A * fade_in * np.exp(-t / tau) * np.sin(2.0 * np.pi * f_old * t + ph0)
        out[idx:idx + L] += tail.astype(np.float32)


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
        xb = _sosfiltfilt_mt(butter(2, [20, 175], "band", fs=SR, output="sos"), mono_low, out_dtype=np.float32)
        xd = resample_poly(xb, 1, DEC)
        del xb
        times, f0, voiced = track_pitch(None, xd=xd)
        if cache is not None:
            cache[trk_key] = (xd, times, f0, voiced)
    if len(times) < 8 or not voiced.any():
        return np.zeros(n, dtype=np.float32)
    ff = fold_frequencies(f0, voiced, lo, hi)
    ff = np.exp(medfilt(np.log(np.maximum(ff, 1e-3)), 5))
    log_ff = np.log(ff)
    fs_f = np.empty(n, dtype=np.float64)
    step = 524_288
    for i in range(0, n, step):
        j = min(n, i + step)
        tc = np.arange(i, j, dtype=np.float64) * (1.0 / SR)
        np.exp(np.interp(tc, times, log_ff), out=fs_f[i:j])         # smooth log-frequency path
    glide_fc = float(np.clip(160.0 / max(glide_ms, 1.0), 1.0, 80.0))
    fs_f = _lp(fs_f, glide_fc, order=1, pad_s=5.0 if glide_fc < 5.0 else 2.0)  # 4 ms default; up to 200 ms portamento
    # amplitude: peak envelope of the band, with a controllable release (note overlap)
    fs = SR / DEC
    env = maximum_filter1d(np.abs(xd), size=max(3, int(0.030 * fs)))
    env = uniform_filter1d(env, size=max(3, int(0.012 * fs)))
    if punch > 0.01:
        _apply_punch_inplace(fs_f, env, fs, punch)
    T = 0.025 + 0.35 * sustain                                      # seconds, release time constant
    env_t = np.arange(len(env), dtype=np.float64) / fs
    logenv = np.log(np.maximum(env, 1e-9)) + env_t / T
    env = np.exp(np.maximum.accumulate(logenv) - env_t / T)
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
    poly_events = _find_poly_events(fs_f, env_t, env, sustain) if sustain >= 0.25 else []
    # Integrate instantaneous frequency into phase in-place (zero extra 100+ MB array)
    carry = 0.0
    for i in range(0, n, step):
        j = min(n, i + step)
        sl = fs_f[i:j]
        np.cumsum(sl, out=sl)
        if carry != 0.0:
            sl += carry
        carry = float(sl[-1])
    fs_f *= (2.0 * np.pi / SR)
    phase = fs_f
    out = _render_osc_mt(phase, env_t, env, wave, octave_2=octave_2)
    if poly_events:
        _add_poly_tails_inplace(out, phase, poly_events, sustain)
    del phase, fs_f
    if wave != "sine":
        out = _lp(out, min(4.0 * hi, 320.0), order=2, out_dtype=np.float32)
    if cache is not None:
        for kk in [c for c in cache if c[0] == "synth"]:
            del cache[kk]
        cache[key] = out
    return out


def _sub_safe_limit(bass: np.ndarray, high: np.ndarray, ceil: float, look_ms: float = 12.0,
                    hi_scale: float = 1.0):
    """Limiter that never touches the sub: the mains (`high`) are turned down just enough that
    bass + high stays under the ceiling. Returns (output, max mains gain reduction in dB)."""
    n_samp = len(bass)
    b = bass.astype(np.float32, copy=False)
    h = high.astype(np.float32, copy=False)
    c = np.float32(ceil)
    hs = np.float32(hi_scale)
    need = np.ones(n_samp, dtype=np.float32)
    any_over = False
    step = 524_288
    for i in range(0, n_samp, step):
        j = min(n_samp, i + step)
        bc = b[i:j, None]
        hc = h[i:j] * hs if hi_scale != 1.0 else h[i:j]
        yc = bc + hc
        over = (yc > c) | (yc < -c)
        if over.any():
            any_over = True
            rows = np.flatnonzero(over.any(axis=1))
            br = bc[rows]
            hr = hc[rows]
            ovr = over[rows]
            with np.errstate(divide="ignore", invalid="ignore"):
                gmax = np.where(hr > 0, (c - br) / hr, (c + br) / -hr)
            gmax = np.clip(np.where(ovr & np.isfinite(gmax), gmax, np.float32(1.0)),
                           np.float32(0.0), np.float32(1.0))
            need[i + rows] = gmax.min(axis=1)
    out = np.empty(h.shape, dtype=np.float32)
    if not any_over:
        for i in range(0, n_samp, step):
            j = min(n_samp, i + step)
            if hi_scale != 1.0:
                np.multiply(h[i:j], hs, out=out[i:j])
            else:
                out[i:j] = h[i:j]
            out[i:j] += b[i:j, None]
        return out, 0.0
    n = max(3, int(SR * look_ms / 1000.0))
    g = minimum_filter1d(need, size=2 * n + 1, mode="nearest")
    del need
    g = uniform_filter1d(g, size=n | 1, mode="nearest")
    gr = float(-20 * np.log10(max(float(g.min()), 1e-6)))
    for i in range(0, n_samp, step):
        j = min(n_samp, i + step)
        gc = g[i:j, None] * hs if hi_scale != 1.0 else g[i:j, None]
        np.multiply(h[i:j], gc, out=out[i:j])
        out[i:j] += b[i:j, None]
    return out, gr


def _rms_chunked(a: np.ndarray) -> float:
    acc = 0.0
    n = len(a)
    step = 524_288
    for i in range(0, n, step):
        c = a[i:min(n, i + step)].astype(np.float64, copy=False)
        acc += float(np.dot(c, c)) if c.ndim == 1 else float(np.sum(c * c))
    return float(np.sqrt(acc / max(1, a.size))) + 1e-12


def _peak999_stereo(x: np.ndarray) -> float:
    n = len(x)
    pk = np.empty(n, dtype=np.float32)
    step = 524_288
    for i in range(0, n, step):
        j = min(n, i + step)
        np.maximum(np.abs(x[i:j, 0]), np.abs(x[i:j, 1]), out=pk[i:j])
    return float(np.percentile(pk, 99.9)) + 1e-9


def _mids_rms_chunked(mono_x: np.ndarray) -> float:
    """150-4000 Hz RMS computed in overlapping 10s chunks (~8 MB peak instead of ~280 MB)."""
    sos_lp = butter(2, 4000, "low", fs=SR, output="sos")
    sos_hp = butter(2, 150, "high", fs=SR, output="sos")
    n = len(mono_x)
    step = SR * 10
    pad = SR // 2
    acc = 0.0
    for i in range(0, n, step):
        j = min(n, i + step)
        a = max(0, i - pad)
        b = min(n, j + pad)
        seg = sosfiltfilt(sos_hp, sosfiltfilt(sos_lp, mono_x[a:b]))
        core = seg[i - a:j - a]
        acc += float(np.dot(core, core))
    return float(np.sqrt(acc / max(1, n))) + 1e-12


def rebass(ref: np.ndarray, p: dict, cache: dict | None = None) -> tuple[np.ndarray, dict]:
    """Rebuild the low end of `ref` (float32 stereo). Returns (processed, info)."""
    lo, hi = sub_range(p)
    xo = crossover_hz(p)
    amount = float(p["amount"])
    hp_hz = max(float(p["subsonic_hz"]), 0.85 * lo)
    mud_db = float(p["mud_cut_db"])
    upper_amt = float(p["upper_bass"])

    k_ml = ("mono_low", len(ref), round(xo, 2))
    k_mids = ("mids_rms", len(ref))
    need_ml = cache is None or k_ml not in cache
    need_mids = cache is None or k_mids not in cache
    if need_ml or need_mids:
        mono_x = _mono_f64(ref)
        if need_mids:
            mids_r = _mids_rms_chunked(mono_x)
            if cache is not None:
                cache[k_mids] = mids_r
        else:
            mids_r = cache[k_mids]
        if need_ml:
            mono_low = _lp(mono_x, xo, out_dtype=np.float32)
            if cache is not None:
                cache[k_ml] = mono_low
        else:
            mono_low = cache[k_ml]
        del mono_x
    else:
        mids_r = cache[k_mids]
        mono_low = cache[k_ml]

    fold = resynth_bass(
        mono_low, lo, hi, float(p["sustain"]), p["wave"], cache,
        punch=float(p.get("punch", 0.0)),
        leveling=float(p.get("leveling", 0.4)),
        glide_ms=float(p.get("glide_ms", 4.0)),
        octave_2=float(p.get("octave_2", 0.0)),
    )

    # level the sub against the music (not against the old bass), so it is always the dominant low end
    g = float(np.clip(10 ** ((3.0 + 9.0 * amount) / 20) * mids_r / _rms_chunked(fold), 0.1, 6.0))
    bass = fold * np.float32(g)
    if upper_amt > 0.0:
        upper = mono_low - _lp(mono_low, hi * 1.15, out_dtype=np.float32)  # original bass above the window
        bass += np.float32(upper_amt * g * 0.5) * upper
        del upper
    bass = _hp(bass, hp_hz, order=4, out_dtype=np.float32)                 # nothing below the lowest note

    km = ("hi_band", len(ref), round(xo, 2), round(mud_db, 2))
    if cache is not None and km in cache:
        hi_band, ph = cache[km]
    else:
        # Release old hi_band before filtering to avoid holding two stereo tracks at once
        if cache is not None:
            for kk in [c for c in cache if c[0] == "hi_band"]:
                del cache[kk]
        sos_hp = butter(4, xo, "high", fs=SR, output="sos")
        sos_pk = _peaking_sos(250.0, -mud_db / 2.0, 0.8) if abs(mud_db) >= 0.01 else None
        hi_band = _sosfiltfilt_mt(sos_hp, ref, out_dtype=np.float32, sos2=sos_pk)
        ph = _peak999_stereo(hi_band)
        if cache is not None:
            cache[km] = (hi_band, ph)

    ceil = 10 ** (p["ceiling_db"] / 20.0)
    bp = float(np.max(np.abs(bass))) + 1e-9
    sc = ceil * 10 ** (p["loud_db"] / 20.0) / (bp + 0.7 * ph)              # static gain: room for sub AND mains
    bass *= np.float32(sc)
    hi_scale = sc
    bp = float(np.max(np.abs(bass))) + 1e-9
    if bp > 0.95 * ceil:                                                   # the sub itself is never limited
        k = 0.95 * ceil / bp
        bass *= np.float32(k)
        hi_scale *= k
    y, gr = _sub_safe_limit(bass, hi_band, ceil, hi_scale=hi_scale)
    del bass
    return y, {"limiter_gr_db": gr, "subsonic_hz": hp_hz, "range": (lo, hi), "crossover": xo,
               "mono_below": xo}
