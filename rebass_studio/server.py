"""Local engine: serves the UI and a small JSON API on 127.0.0.1 only."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from . import __version__, analyze, dsp, pipeline, presets

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 600 * 1024 * 1024
ALLOWED_EXT = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif", ".mp4"}
FORMATS = ("wav", "flac", "mp3")


class State:
    def __init__(self, workdir: Path):
        self.work = workdir
        self.tracks: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.work.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - 24 * 3600                       # tidy leftovers from old sessions
        for d in self.work.iterdir():
            try:
                if d.is_dir() and d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    def start_job(self, track, body) -> str:
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "status": "running", "steps": [], "progress": 0.0, "result": None,
               "error": None, "name": track["name"]}
        with self.lock:
            self.jobs[jid] = job
        threading.Thread(target=self._run_job, args=(job, track, body), daemon=True).start()
        return jid

    def _run_job(self, job, track, body):
        def log(msg):
            job["steps"].append({"t": round(time.time(), 2), "msg": msg})
        try:
            fmt = body.get("format") if body.get("format") in FORMATS else "wav"
            out_dir = self.work / job["id"]
            out_dir.mkdir()
            key = body.get("preset") if body.get("preset") in presets.PRESETS else None
            extra = body.get("params") if isinstance(body.get("params"), dict) else {}
            params = presets.build(key, extra)
            log(f"Approach: {presets.PRESETS[key]['label']}" if key else "Approach: your own settings")
            job["result"] = pipeline.run(track["path"], str(out_dir), params, fmt, log,
                                         lambda f: job.__setitem__("progress", f))
            job["result"]["download_name"] = safe_name(track["name"], fmt)
            job["status"] = "done"
        except Exception as e:                                  # surfaced to the UI, not swallowed
            job["status"] = "error"
            job["error"] = str(e) if isinstance(e, dsp.AudioError) else f"Unexpected error: {type(e).__name__}: {e}"
            log("Stopped: " + job["error"])


def safe_name(name: str, fmt: str) -> str:
    stem = re.sub(r"[^\w\-. ()]+", "_", Path(name).stem, flags=re.U).strip(" .") or "track"
    return f"{stem[:80]} (rebass).{fmt}"


# ----------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "RebassStudio/" + __version__
    state: State = None  # set by start()

    def log_message(self, *a):  # quiet
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        return host in ("127.0.0.1", "localhost", "[::1]")     # blocks DNS-rebinding

    def _origin_ok(self):
        o = self.headers.get("Origin")
        return (not o) or urlparse(o).hostname in ("127.0.0.1", "localhost", "::1")

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ValueError("body too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def _file(self, path, ctype=None, download=None):
        if not os.path.isfile(path):
            return self._json({"error": "not found"}, 404)
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)$", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers(); return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype or mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition",
                             f"attachment; filename=\"{download.encode('ascii', 'replace').decode()}\"; "
                             f"filename*=UTF-8''{quote(download)}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "bad host"}, 403)
        u = urlparse(self.path)
        S = self.state
        if u.path in ("/", "/index.html"):
            return self._file(str(STATIC / "index.html"), "text/html; charset=utf-8")
        if u.path == "/icon.png":
            return self._file(str(STATIC / "icon.png"), "image/png")
        if u.path in ("/assets/rebass_studio_logo_cropped.png", "/rebass_studio_logo_cropped.png"):
            return self._file(str(STATIC / "rebass_studio_logo_cropped.png"), "image/png")
        if u.path == "/api/state":
            return self._json({
                "version": __version__,
                "presets": {k: {"label": v["label"], "blurb": v["blurb"], "params": v["params"]}
                            for k, v in presets.PRESETS.items()},
                "limits": {k: list(v) for k, v in presets.LIMITS.items()},
                "defaults": presets.defaults(),
                "ffmpeg": bool(shutil.which("ffmpeg")),
            })
        if u.path == "/api/analyze":                             # re-suggest after slow / pitch changes
            q = parse_qs(u.query)
            t = S.tracks.get((q.get("track_id") or [""])[0])
            if not t or t.get("hist") is None:
                return self._json({"error": "no analysis"}, 404)
            try:
                speed = min(1.25, max(0.55, float((q.get("speed") or ["1"])[0])))
                semi = min(4.0, max(-12.0, float((q.get("pitch") or ["0"])[0])))
                tune = float((q.get("tune") or ["30"])[0])
            except ValueError:
                return self._json({"error": "bad numbers"}, 400)
            sug = analyze.suggest(t["hist"], speed * 2.0 ** (semi / 12.0), tune)
            best_lo = max(sug["options"], key=lambda o: o["fit"] or -1)["lo"] if sug["options"] else tune
            sug["recommendation"] = analyze.recommend_style(t.get("profile"), best_lo)
            return self._json(sug)
        m = re.match(r"^/api/jobs/([0-9a-f]{12})$", u.path)
        if m:
            job = S.jobs.get(m.group(1))
            if not job:
                return self._json({"error": "unknown job"}, 404)
            res = job["result"]
            slim = {k: v for k, v in res.items() if k not in ("output", "original")} if res else None
            return self._json({"status": job["status"], "steps": job["steps"], "progress": job["progress"],
                               "error": job["error"], "result": slim, "name": job["name"]})
        m = re.match(r"^/media/([0-9a-f]{12})/(original|output)$", u.path)
        if m:
            job = S.jobs.get(m.group(1))
            if not job or job["status"] != "done":
                return self._json({"error": "not ready"}, 404)
            which = m.group(2)
            path = job["result"]["output" if which == "output" else "original"]
            ctype = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}[
                job["result"]["format"] if which == "output" else "wav"]
            return self._file(path, ctype)
        m = re.match(r"^/download/([0-9a-f]{12})$", u.path)
        if m:
            job = S.jobs.get(m.group(1))
            if not job or job["status"] != "done":
                return self._json({"error": "not ready"}, 404)
            r = job["result"]
            q = parse_qs(u.query)
            req_fmt = (q.get("fmt") or [r["format"]])[0]
            if req_fmt not in FORMATS:
                req_fmt = r["format"]
            custom_name = (q.get("name") or [""])[0].strip()
            dl_name = safe_name(custom_name, req_fmt) if custom_name else safe_name(job["name"], req_fmt)
            if custom_name:
                stem = re.sub(r"[^\w\-. ()]+", "_", Path(custom_name).stem, flags=re.U).strip(" .") or "track"
                dl_name = f"{stem[:100]}.{req_fmt}"
            src_path = r["output"]
            if req_fmt != r["format"]:
                alt_path = str(Path(src_path).with_suffix("." + req_fmt))
                if not os.path.isfile(alt_path):
                    dec = dsp.decode(src_path)
                    pcm = dsp.to_pcm16(dec, dither=False)
                    del dec
                    dsp.write_audio(alt_path, pcm, req_fmt)
                    del pcm
                    pipeline._trim_heap()
                src_path = alt_path
            return self._file(src_path, download=dl_name)
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._host_ok() or not self._origin_ok():
            return self._json({"error": "forbidden"}, 403)
        u = urlparse(self.path)
        try:
            if u.path == "/api/upload":
                return self._upload(u)
            body = self._body()
            if u.path == "/api/process":
                t = self.state.tracks.get(body.get("track_id"))
                if not t:
                    return self._json({"error": "Upload a track first."}, 400)
                return self._json({"job": self.state.start_job(t, body)})
            if u.path == "/api/browse-folder":
                return self._browse_folder(body)
            if u.path == "/api/export-to":
                return self._export_to(body)
        except (ValueError, KeyError) as e:
            return self._json({"error": f"bad request: {e}"}, 400)
        self._json({"error": "not found"}, 404)

    def _drain(self):
        """Read and discard an unwanted request body so the client can receive our error."""
        left = min(int(self.headers.get("Content-Length") or 0), MAX_UPLOAD)
        while left > 0:
            chunk = self.rfile.read(min(1 << 20, left))
            if not chunk:
                break
            left -= len(chunk)

    def _upload(self, u):
        S = self.state
        q = parse_qs(u.query)
        name = os.path.basename((q.get("name") or ["track"])[0])[:200] or "track"
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            self._drain()
            return self._json({"error": f"Unsupported file type {ext or '(none)'}. "
                                        "Use MP3, WAV, FLAC or M4A."}, 400)
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_UPLOAD:
            self._drain()
            return self._json({"error": "File is empty or larger than 600 MB."}, 400)
        tid = uuid.uuid4().hex[:12]
        d = S.work / ("up-" + tid)
        d.mkdir()
        path = d / ("source" + ext)
        left = n
        with open(path, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk); left -= len(chunk)
        try:
            x = dsp.decode(str(path))                           # validates it really is audio
        except dsp.AudioError as e:
            shutil.rmtree(d, ignore_errors=True)
            return self._json({"error": str(e)}, 400)
        dur = len(x) / dsp.SR
        try:
            hist = analyze.note_histogram(x)
            prof = analyze.profile_bassline(x)
        except Exception:                                       # analysis is a bonus, never a blocker
            hist, prof = None, None
        del x
        pipeline._trim_heap()
        S.tracks[tid] = {"path": str(path), "name": name, "hist": hist, "profile": prof}
        sug = analyze.suggest(hist) if hist is not None else None
        if sug is not None:
            best_lo = max(sug["options"], key=lambda o: o["fit"] or -1)["lo"] if sug["options"] else 25.0
            sug["recommendation"] = analyze.recommend_style(prof, best_lo)
        return self._json({"track_id": tid, "name": name, "duration_s": dur,
                           "analysis": sug})

    def _browse_folder(self, body):
        """Open a native OS folder picker when available; returns {path} or {cancelled/error}."""
        import subprocess
        start_dir = str(body.get("initial") or Path.home())
        if not os.path.isdir(start_dir):
            start_dir = str(Path.home())
        for cmd in (
            ["zenity", "--file-selection", "--directory", f"--filename={start_dir}/", "--title=Select Export Folder"],
            ["kdialog", "--getexistingdirectory", start_dir, "--title", "Select Export Folder"],
        ):
            if shutil.which(cmd[0]):
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                    if r.returncode == 0 and r.stdout.strip():
                        return self._json({"path": r.stdout.strip()})
                    return self._json({"cancelled": True})
                except Exception:
                    break
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
            p = filedialog.askdirectory(initialdir=start_dir, title="Select Export Folder")
            root.destroy()
            return self._json({"path": p} if p else {"cancelled": True})
        except Exception:
            return self._json({"error": "Native folder picker unavailable; type a folder path or leave blank for browser download."})

    def _export_to(self, body):
        """Write a finished job's audio directly to a chosen local directory with custom filename/format."""
        jid = str(body.get("job_id") or "")
        job = self.state.jobs.get(jid)
        if not job or job["status"] != "done":
            return self._json({"error": "Job is not ready."}, 404)
        dest_dir = str(body.get("directory") or "").strip()
        if not dest_dir:
            return self._json({"error": "No destination directory specified."}, 400)
        dest_path = Path(dest_dir).expanduser()
        if not dest_path.is_dir():
            return self._json({"error": f"Folder does not exist: {dest_dir}"}, 400)
        r = job["result"]
        fmt = body.get("format") if body.get("format") in FORMATS else r["format"]
        raw_name = str(body.get("filename") or "").strip() or Path(r["download_name"]).stem
        stem = re.sub(r"[^\w\-. ()]+", "_", Path(raw_name).stem if raw_name.lower().endswith(("." + fmt, ".wav", ".flac", ".mp3")) else raw_name, flags=re.U).strip(" .") or "track"
        out_file = dest_path / f"{stem[:100]}.{fmt}"
        try:
            if fmt == r["format"]:
                shutil.copy2(r["output"], out_file)
            else:
                dec = dsp.decode(r["output"])
                pcm = dsp.to_pcm16(dec, dither=False)
                del dec
                dsp.write_audio(str(out_file), pcm, fmt)
                del pcm
                pipeline._trim_heap()
        except Exception as e:
            return self._json({"error": f"Could not save file: {e}"}, 500)
        return self._json({"saved": str(out_file), "format": fmt})


def start(port=8765) -> ThreadingHTTPServer:
    """Bind the server (non-blocking: call serve_forever yourself / in a thread)."""
    Handler.state = State(Path(tempfile.gettempdir()) / "rebass-studio-work")
    if not shutil.which("ffmpeg"):
        raise dsp.AudioError("ffmpeg was not found. Install it (see README) and start again.")
    for p in range(port, port + 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", p), Handler)
        except OSError:
            continue
    raise OSError("no free port found")


def serve(port=8765, open_browser=True):
    """Server-only mode (optionally opening the default browser)."""
    try:
        httpd = start(port)
    except Exception as e:
        print("ERROR:", e, file=sys.stderr); sys.exit(1)
    url = f"http://127.0.0.1:{httpd.server_port}/"
    print(f"Rebass Studio {__version__} running at {url}  (Ctrl+C to quit)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nBye.")
