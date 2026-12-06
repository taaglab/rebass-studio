"""DSP + inspector tests, including negative controls (the checker must be able to fail)."""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent))
import synth
from rebass_studio import analyze, dsp, pipeline, presets, qa


def band(x, lo, hi, n=16384):
    f, p = qa._psd(x.mean(axis=1) if x.ndim > 1 else x, n)
    return qa._band_db(f, p, lo, hi)


class DspTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        cls.src, cls.hot = d + "/a.wav", d + "/hot.wav"
        synth.make(cls.src, secs=16); synth.make(cls.hot, secs=16, hot=True)
        cls.ref = dsp.decode(cls.src)

    def run_preset(self, src, name, fmt="wav", **extra):
        return pipeline.run(src, tempfile.mkdtemp(), presets.build(name, extra), fmt, lambda m: None)

    def test_every_approach_passes_and_is_clip_free(self):
        for name in presets.PRESETS:
            r = self.run_preset(self.src, name)
            self.assertTrue(r["passed"], (name, [c for c in r["checks"] if not c["pass"]]))
            self.assertEqual(int(np.sum(np.abs(dsp.decode(r["output"])) >= 0.9995)), 0, name)

    def test_formats(self):
        for fmt in ("flac", "mp3"):
            r = self.run_preset(self.src, "smooth", fmt)
            self.assertTrue(r["passed"], fmt); self.assertTrue(r["output"].endswith(fmt))

    def test_window_goes_down_to_18hz_and_sub_dominates(self):
        """The core promise: bass lives in the chosen window, nothing above out-shouts it."""
        for lo, hi in ((18, 35), (25, 50)):
            y, info = dsp.rebass(self.ref, presets.build("smooth", dict(low_hz=lo, high_hz=hi, upper_bass=0)))
            sub, above = band(y, lo, hi), band(y, hi * 1.2, 120)
            self.assertGreater(sub - above, 10, (lo, hi, sub, above))
            mids, mids_o = band(y, 400, 4000), band(self.ref, 400, 4000)
            self.assertLess((above - mids) - (band(self.ref, hi * 1.2, 120) - mids_o), -6)   # old upper bass gone
            self.assertGreater((sub - mids) - (band(self.ref, lo, hi) - mids_o), 5)           # sub really there

    def test_window_moves_the_bass(self):
        peaks = []
        for lo, hi in ((20, 35), (40, 70)):
            y, _ = dsp.rebass(self.ref, presets.build("smooth", dict(low_hz=lo, high_hz=hi, upper_bass=0)))
            fr, db = qa.spectrum_curve(y, 15, 120, 300); peaks.append(fr[int(np.argmax(db))])
        self.assertLess(peaks[0], 36); self.assertGreater(peaks[1], peaks[0] + 8)

    def test_waveforms_have_the_right_harmonics(self):
        t = np.arange(dsp.SR * 4) / dsp.SR
        mono = np.sin(2 * np.pi * 60 * t)
        h3 = lambda s: band(s, 85, 95, 65536) - band(s, 25, 35, 65536)     # 3rd harmonic re fundamental (30 Hz)
        sine = dsp.resynth_bass(mono, 25, 50, 0.0, "sine")
        tri = dsp.resynth_bass(mono, 25, 50, 0.0, "triangle")
        cr = dsp.resynth_bass(mono, 25, 50, 0.0, "crunch")
        self.assertLess(h3(sine), -50)
        self.assertAlmostEqual(h3(tri), -19.1, delta=3.0)                  # triangle: 1/9 power
        self.assertGreater(h3(cr), h3(tri) + 5)                            # crunch is rougher still

    def test_overlap_makes_notes_ring_on(self):
        mono = dsp._lp(self.ref.astype(float), 120).mean(axis=1)
        a = dsp.resynth_bass(mono, 25, 50, 0.0, "sine")
        b = dsp.resynth_bass(mono, 25, 50, 0.9, "sine")
        self.assertGreater(float(np.sum(b ** 2)), float(np.sum(a ** 2)) * 1.1)    # tails add real energy
        self.assertTrue(np.all(np.isfinite(b)))

    def test_pitch_tracker_and_octave_folding(self):
        t = np.arange(dsp.SR * 6) / dsp.SR
        for f in (55.0, 80.0, 38.0):
            xb = np.sin(2 * np.pi * f * t) * np.minimum(1, t * 20)
            tm, f0, v = dsp.track_pitch(xb)
            self.assertAlmostEqual(float(np.median(f0[v])), f, delta=f * 0.02, msg=f)
        ff = dsp.fold_frequencies(np.array([55.0, 55.0, 110.0, 19.0]), np.array([True] * 4), 25, 50)
        self.assertAlmostEqual(ff[0], 27.5, delta=0.01)                       # 55 -> 27.5 (highest image <= 50)
        self.assertTrue(np.all((ff >= 24) & (ff <= 52)), ff)                    # 19 Hz is folded UP into the window

    def test_pure_engine_makes_a_real_sine(self):
        mono = dsp._lp(self.ref.astype(float), 120).mean(axis=1)
        pure = dsp.resynth_bass(mono, 25, 50, 0.0, "sine")
        st = lambda m: np.stack([m, m], 1).astype(np.float32)
        self.assertGreater(qa.sub_purity(st(pure), 25, 50), 0.85)
        # calibration: a perfect sine must score ~1.0, a two-tone mud must not
        t = np.arange(dsp.SR * 20) / dsp.SR
        self.assertGreater(qa.sub_purity(st(np.sin(2 * np.pi * 35 * t)), 25, 50), 0.97)
        self.assertLess(qa.sub_purity(st(np.sin(2 * np.pi * 30 * t) + np.sin(2 * np.pi * 44 * t)), 25, 50), 0.7)

    def test_all_waveforms_pass_inspection(self):
        for wave in ("sine", "triangle", "crunch"):
            r = self.run_preset(self.src, "smooth", wave=wave)
            self.assertTrue(r["passed"], (wave, [c for c in r["checks"] if not c["pass"]]))

    def test_loud_hot_master_stays_clean_and_under_ceiling(self):
        ref = dsp.decode(self.hot)
        P = presets.build("smooth", dict(amount=1, loud_db=3))
        y, info = dsp.rebass(ref, P)
        self.assertLessEqual(float(np.abs(y).max()), 10 ** (-0.3 / 20) + 1e-3)
        sub = dsp._lp(dsp._hp(y.mean(axis=1).astype(float), 8, 2), 45, 4)           # the sub band of the output
        self.assertGreater(qa.sub_purity(np.stack([sub, sub], 1).astype(np.float32), *info["range"]), 0.8)

    def test_slow_down_changes_duration_and_pitch(self):
        a = dsp.decode(self.src); b = dsp.decode(self.src, 0.85, 0)
        self.assertAlmostEqual(len(b) / len(a), 1 / 0.85, delta=0.01)
        c = dsp.decode(self.src, 1.0, -5)                                       # pitch-only: tempo kept
        self.assertAlmostEqual(len(c) / len(a), 1.0, delta=0.01)

    def test_refinement_loop_recovers_from_extreme_settings(self):
        p = presets.sanitize({"amount": 1, "loud_db": 3, "ceiling_db": -0.3, "mud_cut_db": 0})
        r = pipeline.run(self.hot, tempfile.mkdtemp(), p, "wav", lambda m: None)   # already-clipped master
        self.assertGreaterEqual(len(r["attempts"]), 2)
        self.assertEqual(int(np.sum(np.abs(dsp.decode(r["output"])) >= 0.9995)), 0)
        self.assertLess(len(r["attempts"][-1]["failed"]), len(r["attempts"][0]["failed"]))

    def test_inspector_flags_bad_audio(self):
        P = presets.build("smooth", dict(amount=0.9))
        y, info = dsp.rebass(self.ref, P)
        rep = qa.inspect(np.clip(y * 3, -1, 1), self.ref, P, info)
        self.assertFalse(rep["passed"])
        self.assertIn("No clipping", {c["title"] for c in rep["checks"] if not c["pass"]})
        self.assertFalse(qa.inspect(self.ref, self.ref, P, info)["passed"])       # untouched = no sub
        wide = y.copy(); wide[:, 0] = -y[:, 1]                                     # out-of-phase bass
        self.assertFalse(next(c for c in qa.inspect(wide, self.ref, P, info)["checks"] if c["key"] == "mono_sub")["pass"])

    def test_analysis_finds_the_songs_bass_and_suggests_fitting_windows(self):
        hist = analyze.note_histogram(self.ref)
        sug = analyze.suggest(hist, 1.0, 27)
        self.assertTrue({n["name"] for n in sug["notes"]} & {"A", "A#", "B", "G", "C"})   # synth: Bb1/C2/G1 + A1 kick
        self.assertEqual([o["id"] for o in sug["options"]], ["ultra", "deep", "balanced", "punchy"])
        for o in sug["options"]:
            self.assertGreaterEqual(o["hi"], o["lo"] * 1.5 - 1); self.assertGreaterEqual(o["fit"], 50)
            hz = float(o["landing"].split("at ")[1].split(" ")[0])
            self.assertTrue(o["lo"] - 1 <= hz <= o["hi"] + 1, o)       # main note lands inside the window
        slowed = analyze.suggest(hist, 0.85, 27)
        self.assertNotEqual([o["landing"] for o in sug["options"]], [o["landing"] for o in slowed["options"]])
        self.assertIsNone(analyze.suggest(np.zeros_like(hist))["options"][0]["fit"])   # silence: safe defaults
        prof = analyze.profile_bassline(self.ref)
        self.assertFalse(prof["empty"])
        rec = analyze.recommend_style(prof, 27)
        self.assertIn(rec["preset"], presets.PRESETS)
        self.assertIn("sustain", rec["params"]); self.assertIn("leveling", rec["params"])

    def test_suggestions_stay_in_subwoofer_territory_for_any_song(self):
        """Regression: a song whose bass lives at 60-90 Hz must not pull windows up to ~76 Hz."""
        h = np.zeros(len(analyze.CENTERS)); h[(analyze.CENTERS > 64) & (analyze.CENTERS < 80)] = 1.0   # all bass at 64-80 Hz
        for tune in (18, 27, 30, 45):
            for o in analyze.suggest(h, 1.0, tune)["options"]:
                if o["id"] == "ultra":
                    self.assertGreaterEqual(o["lo"], 18, (tune, o))
                else:
                    self.assertGreaterEqual(o["lo"], tune - 1, (tune, o))
                self.assertLessEqual(o["hi"], max(60, 1.9 * tune) + 1, (tune, o))
        for o in analyze.suggest(h, 1.0, 27)["options"]:
            self.assertLessEqual(o["hi"], 60)                              # the user's 27 Hz sub: never above 60
        hi_tune = analyze.suggest(h, 1.0, 50)["options"]                   # higher tunings stay open
        self.assertGreaterEqual(min(o["lo"] for o in hi_tune if o["id"] != "ultra"), 49)

    def test_sanitize_clamps_and_keeps_window_usable(self):
        p = presets.sanitize({"amount": 50, "low_hz": 5, "high_hz": 19, "speed": "abc",
                              "loud_db": float("nan"), "wave": "evil", "x": 1})
        self.assertEqual(p["amount"], 1.0); self.assertEqual(p["speed"], 1.0); self.assertEqual(p["wave"], "sine")
        self.assertGreaterEqual(p["low_hz"], 18.0); self.assertGreaterEqual(p["high_hz"], p["low_hz"] * 1.49)
        self.assertNotIn("x", p)

if __name__ == "__main__":
    unittest.main()
