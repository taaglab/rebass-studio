"""End-to-end job: decode -> (re-time) -> rebass -> inspect -> refine -> export."""
from __future__ import annotations

import ctypes
import gc
import os
from typing import Callable

import numpy as np

from . import dsp, presets, qa

MAX_PASSES = 5


def _trim_heap() -> None:
    """Release freed Python/glibc arenas back to the OS on Linux (helps low-RAM ARM devices)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _clipped_count(x: np.ndarray) -> int:
    total = 0
    step = 524_288
    for i in range(0, len(x), step):
        total += int(np.sum(np.abs(x[i:i + step]) >= 0.9995))
    return total


def _rms_db(x: np.ndarray) -> float:
    return 20.0 * np.log10(dsp._rms_chunked(x) + 1e-9)


def adjust(p: dict, failed: list[dict]) -> tuple[dict, list[str]]:
    """Turn failed checks into parameter changes. Returns (new params, human notes)."""
    p = dict(p)
    notes = []
    hints = {c["hint"] for c in failed}
    if "lower_ceiling" in hints:
        p["ceiling_db"] -= 0.5
        notes.append("lowering the output ceiling for more headroom")
    if "less_drive" in hints:
        p["loud_db"] -= 1.0; p["amount"] *= 0.9
        notes.append("easing the limiter drive to remove distortion")
    if "less_bass" in hints:
        p["amount"] *= 0.8
        notes.append("trimming the sub level so vocals and instruments stay up front")
    if "more_bass" in hints and not ({"less_drive", "less_bass"} & hints):
        p["amount"] = min(1.0, p["amount"] * 1.3 + 0.05)
        notes.append("raising the sub-bass level, it came out too weak")
    if "less_upper" in hints:
        p["upper_bass"] *= 0.3
        if p["upper_bass"] < 0.03: p["upper_bass"] = 0.0
        notes.append("removing more of the bass that sits above the sub's range")
    if "less_mud" in hints:
        p["mud_cut_db"] += 2.0
        notes.append("cutting more low-mid mud")
    if "raise_hp" in hints:
        p["subsonic_hz"] = min(40, max(p["subsonic_hz"], 0.85 * p["low_hz"]) + 2)
        notes.append("tightening the subsonic filter")
    return presets.sanitize(p), notes


def run(src: str, out_dir: str, params: dict, fmt: str, log: Callable[[str], None],
        progress: Callable[[float], None] = lambda f: None) -> dict:
    p = presets.sanitize(params)
    retime = p["speed"] != 1 or bool(p["pitch_semitones"])
    log("Decoding and re-timing the track" if retime else "Decoding the track")
    orig = dsp.decode(src)
    secs = len(orig) / dsp.SR
    log(f"Track is {secs:.0f}s; slowing/pitching applied" if retime else f"Track is {secs:.0f}s")

    # Compute all original-track metrics & preview WAV upfront so `orig` can be freed before DSP
    already = _clipped_count(orig)
    if already > 50:
        log(f"Heads-up: the source itself already has {already} clipped samples; the output will not")
    orig_rms_db = _rms_db(orig)
    orig_f, orig_p = qa.psd_32k(orig)
    prev = os.path.join(out_dir, "original.wav")
    pcm0 = dsp.to_pcm16(orig, dither=False)
    dsp.write_audio(prev, pcm0, "wav")
    del pcm0

    if retime:
        del orig
        gc.collect()
        ref = dsp.decode(src, p["speed"], p["pitch_semitones"])
    else:
        ref = orig
        del orig
    progress(0.15)

    attempts, best, cache, ref_cache = [], None, {}, {}
    best_decoded = None
    best_info = None
    out_path = os.path.join(out_dir, f"output.{fmt}")
    tmp_path = os.path.join(out_dir, f"candidate.{fmt}")
    for n in range(1, MAX_PASSES + 1):
        log(f"Pass {n}: rebuilding the low end ({p['low_hz']:.0f}–{p['high_hz']:.0f} Hz window, {p['wave']} wave, level {p['amount']:.2f})")
        y, info = dsp.rebass(ref, p, cache)
        pcm = dsp.to_pcm16(y)
        del y
        dsp.write_audio(tmp_path, pcm, fmt)
        del pcm
        log(f"Pass {n}: inspecting the finished file")
        decoded = dsp.decode(tmp_path)
        n_cmp = min(len(decoded), len(ref))
        rep = qa.inspect(decoded[:n_cmp], ref[:n_cmp], p, info, ref_cache=ref_cache)
        failed = [c for c in rep["checks"] if not c["pass"]]
        score = len(failed)
        attempts.append({"pass": n, "failed": [c["title"] for c in failed], "params": dict(p)})
        if best is None or score < best[0]:
            best = (score, n, dict(p), rep)
            os.replace(tmp_path, out_path)
            best_info = info
            if not failed or n == MAX_PASSES:
                best_decoded = decoded
            else:
                best_decoded = None
        else:
            del decoded
        progress(0.15 + 0.7 * n / MAX_PASSES)
        if not failed:
            log(f"Pass {n}: all {len(rep['checks'])} checks passed")
            break
        log(f"Pass {n}: failed → " + "; ".join(c["title"] for c in failed))
        p, notes = adjust(p, failed)
        if n < MAX_PASSES:
            best_decoded = None
            try:
                del decoded
            except UnboundLocalError:
                pass
            gc.collect()
            log("Refining: " + "; ".join(notes) if notes else "Refining parameters")
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    # Free all DSP caches & reference audio before computing the final before/after comparison
    cache.clear()
    ref_cache.clear()
    del ref
    gc.collect()

    score, bn, bp, rep = best
    log("Preparing before/after bass comparison")
    if best_decoded is None:
        best_decoded = dsp.decode(out_path)
    out_dur = len(best_decoded) / dsp.SR
    out_rms_db = _rms_db(best_decoded)
    after_f, after_p = qa.psd_32k(best_decoded)
    del best_decoded
    _trim_heap()

    fr, before = qa.spectrum_curve_from_psd(orig_f, orig_p, 20.0, 20000.0, 180)
    _, after = qa.spectrum_curve_from_psd(after_f, after_p, 20.0, 20000.0, 180)
    lo_b, hi_b = best_info["range"]
    bass_sum = {
        "before": qa.bass_stats_from_psd(orig_f, orig_p, lo_b, hi_b),
        "after": qa.bass_stats_from_psd(after_f, after_p, lo_b, hi_b),
    }
    ref_db = float(max(before.max(), after.max()))
    loud = {"original_db": orig_rms_db, "output_db": out_rms_db}
    progress(1.0)
    log("Done: output passed inspection" if rep["passed"] else
        "Done: best result after refinement (some checks did not fully pass, see report)")
    return {
        "passed": rep["passed"], "checks": rep["checks"], "passes": bn, "attempts": attempts,
        "params": bp, "format": fmt, "duration_s": out_dur,
        "range": [round(v, 1) for v in best_info["range"]],
        "curve": {"hz": [round(float(v), 2) for v in fr],
                  "before": [round(float(v - ref_db), 2) for v in before],
                  "after": [round(float(v - ref_db), 2) for v in after]},
        "summary": bass_sum,
        "purity": round(float(rep["out"].get("purity", 0.0)) * 100.0, 1),
        "peak_db": rep["out"]["true_peak_db"], "loudness": loud, "output": out_path, "original": prev,
    }
