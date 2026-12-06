"""Processing parameters, approaches (presets) and sanitising of incoming values."""
from __future__ import annotations

# name: (min, max, default)
LIMITS = {
    "low_hz":      (18.0, 60.0, 25.0),    # lowest note the sub should play
    "high_hz":     (30.0, 100.0, 50.0),   # highest note the sub should play
    "upper_bass":  (0.0, 1.0, 0.0),       # how much original bass ABOVE the window is kept (0 = none)
    "amount":      (0.0, 1.0, 0.85),      # sub level relative to the rest of the music
    "sustain":     (0.0, 1.0, 0.0),       # note overlap: tails ring on and overlap the next note
    "punch":       (0.0, 1.0, 0.0),       # 808 kick-drop pitch sweep on note attacks
    "leveling":    (0.0, 1.0, 0.4),       # envelope leveling (0 = natural, 1 = constant-excursion SPL)
    "glide_ms":    (0.0, 200.0, 4.0),     # portamento pitch glide between notes (ms)
    "octave_2":    (0.0, 1.0, 0.0),       # clean phase-locked +1 octave 2nd harmonic warmth
    "mud_cut_db":  (0.0, 8.0, 2.5),       # cut around 250 Hz to keep it clean
    "loud_db":     (-3.0, 3.0, 0.5),      # how hard the final limiter is driven
    "ceiling_db":  (-3.0, -0.3, -1.0),    # final true-peak ceiling
    "speed":       (0.55, 1.25, 1.0),     # tape-style: slows tempo AND lowers pitch together
    "pitch_semitones": (-12.0, 4.0, 0.0), # extra pitch-only shift (tempo kept)
    "subsonic_hz": (10.0, 40.0, 10.0),    # filter below this (never lower than 0.85 x lowest note)
}
CHOICES = {"wave": ("sine", "triangle", "crunch")}
WAVE_DEFAULT = "sine"
MIN_RATIO = 1.5          # high note at least this far above the low note (about 0.6 octave)

# Styles change the character of the resynthesized bass. Window, level, speed and pitch are yours.
PRESETS = {
    "smooth": {
        "label": "Smooth Sub",
        "blurb": "Pure sine. Clean, deep and tight.",
        "params": {"wave": "sine", "sustain": 0.0, "punch": 0.0, "leveling": 0.4,
                   "glide_ms": 4.0, "octave_2": 0.0, "mud_cut_db": 2.5, "loud_db": 0.5},
    },
    "punch808": {
        "label": "808 Punch",
        "blurb": "Crisp kick-drop attack into a clean sine.",
        "params": {"wave": "sine", "sustain": 0.1, "punch": 0.55, "leveling": 0.45,
                   "glide_ms": 4.0, "octave_2": 0.0, "mud_cut_db": 2.5, "loud_db": 0.6},
    },
    "spl": {
        "label": "SPL / Demo",
        "blurb": "Constant-excursion leveling for max output.",
        "params": {"wave": "sine", "sustain": 0.15, "punch": 0.1, "leveling": 0.9,
                   "glide_ms": 4.0, "octave_2": 0.0, "mud_cut_db": 3.0, "loud_db": 0.9},
    },
    "glide": {
        "label": "Glide Sub",
        "blurb": "Smooth portamento slides between notes.",
        "params": {"wave": "sine", "sustain": 0.4, "punch": 0.0, "leveling": 0.45,
                   "glide_ms": 110.0, "octave_2": 0.0, "mud_cut_db": 2.5, "loud_db": 0.5},
    },
    "warm": {
        "label": "Warm Octave",
        "blurb": "Pure sine + subtle +1 octave harmonic.",
        "params": {"wave": "sine", "sustain": 0.1, "punch": 0.0, "leveling": 0.4,
                   "glide_ms": 4.0, "octave_2": 0.45, "mud_cut_db": 2.5, "loud_db": 0.5},
    },
    "crunchy": {
        "label": "Crunchy Sub",
        "blurb": "Triangle wave. Extra edge you feel & hear.",
        "params": {"wave": "triangle", "sustain": 0.15, "punch": 0.0, "leveling": 0.4,
                   "glide_ms": 4.0, "octave_2": 0.0, "mud_cut_db": 3.0, "loud_db": 0.8},
    },
    "rolling": {
        "label": "Rolling 808",
        "blurb": "Notes ring out and overlap, 808-style.",
        "params": {"wave": "sine", "sustain": 0.75, "punch": 0.15, "leveling": 0.45,
                   "glide_ms": 12.0, "octave_2": 0.0, "mud_cut_db": 3.0, "loud_db": 0.5},
    },
}


def defaults() -> dict:
    d = {k: v[2] for k, v in LIMITS.items()}
    d["wave"] = WAVE_DEFAULT
    return d


def sanitize(raw: dict | None) -> dict:
    """Clamp every known value into range; drop unknown keys / non-numbers."""
    out = defaults()
    for k, (lo, hi, _d) in LIMITS.items():
        if raw and k in raw:
            try:
                v = float(raw[k])
            except (TypeError, ValueError):
                continue
            if v != v or v in (float("inf"), float("-inf")):
                continue
            out[k] = min(hi, max(lo, v))
    for ck, choices in CHOICES.items():
        if raw and raw.get(ck) in choices:
            out[ck] = raw[ck]
    if out["high_hz"] < out["low_hz"] * MIN_RATIO:         # keep the window usable
        out["high_hz"] = min(LIMITS["high_hz"][1], out["low_hz"] * MIN_RATIO)
        out["low_hz"] = min(out["low_hz"], out["high_hz"] / MIN_RATIO)
    return out


def build(preset: str | None, extra: dict | None = None) -> dict:
    p = defaults()
    if preset in PRESETS:
        p.update(PRESETS[preset]["params"])
    if extra:
        p.update({k: v for k, v in extra.items() if k in LIMITS or k in CHOICES})
    return sanitize(p)
