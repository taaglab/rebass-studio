"""Synthesise a small, song-like test track (kick, bassline, 'vocal', hats) as a WAV."""
import numpy as np, wave

def make(path, secs=24, sr=44100, seed=0, hot=False):
    rng = np.random.default_rng(seed)
    t = np.arange(int(secs * sr)) / sr
    L = np.zeros_like(t); R = np.zeros_like(t)
    beat = 60 / 118
    for k in np.arange(0, secs, beat):                     # kick, 55 Hz sweep
        i = int(k * sr); n = int(0.35 * sr); tt = np.arange(min(n, len(t) - i)) / sr
        f = 55 + 90 * np.exp(-tt * 40)
        s = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * 9)
        L[i:i + len(tt)] += 0.6 * s; R[i:i + len(tt)] += 0.6 * s
    notes = [58.3, 58.3, 65.4, 49.0]                       # bassline
    for j, k in enumerate(np.arange(0, secs, beat * 2)):
        i = int(k * sr); n = int(beat * 2 * sr); tt = np.arange(min(n, len(t) - i)) / sr
        f = notes[j % 4]
        s = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt * 2.5)
        L[i:i + len(tt)] += 0.35 * s; R[i:i + len(tt)] += 0.35 * s
    voc = sum(np.sin(2 * np.pi * 220 * h * t + h) / h for h in range(1, 9)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.4 * t))
    L += 0.12 * voc; R += 0.12 * voc
    pad = np.sin(2 * np.pi * 261 * t) + np.sin(2 * np.pi * 329 * t + 1)
    L += 0.04 * pad; R += 0.04 * np.roll(pad, 300)          # slightly wide
    for k in np.arange(beat / 2, secs, beat):               # hats
        i = int(k * sr); n = int(0.05 * sr); nz = rng.standard_normal(min(n, len(t) - i)) * np.exp(-np.arange(min(n, len(t) - i)) / (0.008 * sr))
        L[i:i + len(nz)] += 0.05 * nz; R[i:i + len(nz)] += 0.05 * nz
    x = np.stack([L, R], 1)
    x *= (1.4 if hot else 0.8) / np.max(np.abs(x))
    x = np.clip(x, -1, 1)                                   # hot=True => already clipping master
    pcm = (x * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
