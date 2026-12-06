"""End-to-end tests over real HTTP. Run: python -m unittest discover -s tests -v"""
import json, sys, tempfile, threading, time, unittest, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import synth
from rebass_studio import dsp, server


class E2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.Handler.state = server.State(Path(tempfile.mkdtemp()))
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_port}"
        cls.src = tempfile.mkdtemp() + "/song.wav"; synth.make(cls.src, secs=16)

    def req(self, path, body=None, raw=None, headers=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        r = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(r) as resp: return resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as e: return e.code, e.read(), e.headers

    def jreq(self, *a, **k):
        c, b, _ = self.req(*a, **k); return c, json.loads(b)

    def upload(self, path=None, name="song.wav"):
        with open(path or self.src, "rb") as f:
            return self.jreq("/api/upload?name=" + name, raw=f.read())

    def wait(self, job):
        for _ in range(300):
            _, j = self.jreq("/api/jobs/" + job)
            if j["status"] != "running": return j
            time.sleep(0.3)
        self.fail("job timeout")

    def test_1_state_has_no_ai_and_exposes_window_limits(self):
        _, s = self.jreq("/api/state")
        self.assertNotIn("backend", s); self.assertEqual(set(s["presets"]), {"smooth", "punch808", "spl", "glide", "warm", "crunchy", "rolling"})
        self.assertEqual(s["limits"]["low_hz"][0], 18.0)
        for gone in ("/api/backend", "/api/backend/dismiss"):
            self.assertEqual(self.req(gone, body={})[0], 404)

    def test_2_security(self):
        self.assertEqual(self.req("/api/state", headers={"Host": "evil.example.com"})[0], 403)
        self.assertEqual(self.req("/api/process", body={}, headers={"Origin": "https://evil.example.com"})[0], 403)
        self.assertEqual(self.upload(name="x.exe")[0], 400)
        bad = tempfile.mkdtemp() + "/bad.mp3"
        with open(bad, "wb") as f: f.write(b"not audio" * 100)
        c, j = self.upload(bad, "bad.mp3"); self.assertEqual(c, 400); self.assertIn("Could not read", j["error"])

    def test_3_custom_job_end_to_end_with_18hz_window(self):
        c, t = self.upload(); self.assertEqual(c, 200)
        params = {"low_hz": 18, "high_hz": 40, "wave": "triangle", "sustain": 0.5, "speed": 0.85,
                  "pitch_semitones": -2, "upper_bass": 0, "amount": 0.6, "evil": 1}
        _, j = self.jreq("/api/process", {"track_id": t["track_id"], "preset": None, "format": "flac", "params": params})
        r = self.wait(j["job"]); self.assertEqual(r["status"], "done", r.get("error"))
        res = r["result"]
        self.assertTrue(res["passed"], [c for c in res["checks"] if not c["pass"]])
        self.assertEqual(res["range"], [18.0, 40.0]); self.assertEqual(res["params"]["wave"], "triangle")
        self.assertNotIn("evil", res["params"])
        self.assertAlmostEqual(res["duration_s"], 16 / 0.85, delta=0.3)     # speed 85% => longer; pitch-only keeps tempo
        c, body, h = self.req("/download/" + j["job"])
        self.assertEqual(c, 200); self.assertIn("(rebass).flac", h["Content-Disposition"]); self.assertEqual(body[:4], b"fLaC")
        c, part, _ = self.req("/media/" + j["job"] + "/output", headers={"Range": "bytes=0-99"})
        self.assertEqual((c, len(part)), (206, 100))
        p = tempfile.mkdtemp() + "/o.flac"
        with open(p, "wb") as f: f.write(body)
        x = dsp.decode(p)                                                 # independent re-inspection of the bytes
        self.assertEqual(int(np.sum(np.abs(x) >= 0.9995)), 0); self.assertLess(20 * np.log10(np.abs(x).max()), -0.5)

    def test_3b_upload_returns_analysis_and_reanalysis_follows_slowdown(self):
        c, t = self.upload(); self.assertEqual(c, 200)
        a = t["analysis"]; self.assertEqual(len(a["options"]), 4); self.assertTrue(a["notes"])
        c, b = self.jreq(f"/api/analyze?track_id={t['track_id']}&speed=0.8&pitch=-2&tune=27")
        self.assertEqual(c, 200); self.assertNotEqual(a["options"][2]["landing"], b["options"][2]["landing"])
        c, hi = self.jreq(f"/api/analyze?track_id={t['track_id']}&tune=50")
        self.assertGreaterEqual(min(o["lo"] for o in hi["options"] if o["id"] != "ultra"), 49)   # higher tunings are supported
        self.assertEqual(self.jreq("/api/analyze?track_id=nope")[0], 404)

    def test_4_approach_buttons(self):
        _, t = self.upload()
        for key in ("smooth", "crunchy", "rolling"):
            _, j = self.jreq("/api/process", {"track_id": t["track_id"], "preset": key, "format": "wav", "params": {}})
            r = self.wait(j["job"]); self.assertEqual(r["status"], "done", r.get("error"))
            self.assertTrue(r["result"]["passed"], key)

if __name__ == "__main__":
    unittest.main()
