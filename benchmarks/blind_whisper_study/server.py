"""Lightweight stdlib HTTP server for the blinded whisper listening study.

SECURITY & BLINDING:
  - Serves ONLY `static/index.html`, `trials.json`, `audio/*.wav`, and `refs/*.wav`.
  - NEVER serves `answer_key.json` or `responses/*` (404 enforced).
  - Assigns each listener a deterministic balanced 24-trial block (20 main + 4 catch) with
    freshly shuffled clip order per trial so position bias cancels out across 12-16 listeners.
  - Zero immediate identity reveal on submission: writes to `responses/submissions.jsonl`
    and returns a plain receipt hash.

Usage:
    uv run python benchmarks/blind_whisper_study/server.py \
        --pack-dir data/voice_lab/blind_whisper_study_pack \
        --responses-dir data/voice_lab/blind_whisper_study_responses \
        --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.server
import json
import pathlib
import random
import threading
import urllib.parse
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
STATIC_HTML = HERE / "static" / "index.html"


def _assign_trials(public_pack: dict[str, Any], listener_id: str, n_select: int = 24) -> list[dict[str, Any]]:
    seed_int = int(hashlib.sha256(listener_id.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    trials = list(public_pack["trials"])
    rng.shuffle(trials)
    selected = trials[: min(n_select, len(trials))]
    out = []
    for t in selected:
        clips = list(t["clips"])
        rng.shuffle(clips)
        labeled = []
        for idx, c in enumerate(clips):
            labeled.append({
                "slot": chr(ord("A") + idx),
                "clip_id": c["clip_id"],
                "url": c["url"],
            })
        out.append({
            "trial_id": t["trial_id"],
            "text": t["text"],
            "ref_url": t["ref_url"],
            "clips": labeled,
        })
    return out


class StudyHandler(http.server.BaseHTTPRequestHandler):
    pack_dir: pathlib.Path
    responses_file: pathlib.Path
    public_pack: dict[str, Any]
    write_lock: threading.Lock

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: pathlib.Path, content_type: str) -> None:
        if not path.is_file():
            self._send_json(404, {"error": "not found"})
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_file(STATIC_HTML, "text/html; charset=utf-8")
            return
        if path == "/api/health":
            self._send_json(200, {"ok": True, "n_trials": len(self.public_pack["trials"])})
            return
        if path == "/api/session":
            lid = (qs.get("listener_id", [""])[0]).strip()
            if not lid or len(lid) > 80:
                self._send_json(400, {"error": "Provide a valid listener_id (1-80 chars)."})
                return
            n_req = int(self.public_pack.get("trials_per_listener", 24))
            assigned = _assign_trials(self.public_pack, lid, n_select=n_req)
            self._send_json(200, {
                "listener_id": lid,
                "title": self.public_pack.get("title", "Blind Listening Study"),
                "target_lufs": self.public_pack.get("target_lufs", -23.0),
                "n_trials": len(assigned),
                "trials": assigned,
            })
            return
        if path.startswith("/audio/") and path.endswith(".wav"):
            fname = pathlib.PurePosixPath(path).name
            if not fname.startswith("clip_") or ".." in path:
                self._send_json(404, {"error": "not found"})
                return
            self._send_file(self.pack_dir / "audio" / fname, "audio/wav")
            return
        if path.startswith("/refs/") and path.endswith(".wav"):
            fname = pathlib.PurePosixPath(path).name
            if not fname.startswith("ref_") or ".." in path:
                self._send_json(404, {"error": "not found"})
                return
            self._send_file(self.pack_dir / "refs" / fname, "audio/wav")
            return

        # Explicitly block answer_key.json or anything else
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/submit":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                raise ValueError("Invalid payload length")
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Bad JSON: {exc}"})
            return

        lid = str(payload.get("listener_id") or "").strip()
        responses = payload.get("responses")
        if not lid or not isinstance(responses, list) or not responses:
            self._send_json(400, {"error": "listener_id and non-empty responses[] are required"})
            return

        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        record = {
            "submitted_at_utc": ts,
            "listener_id": lid,
            "headphones_confirmed": bool(payload.get("headphones_confirmed", False)),
            "consent_confirmed": bool(payload.get("consent_confirmed", False)),
            "notes": str(payload.get("notes") or "")[:500],
            "responses": responses,
        }
        receipt = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        record["receipt_id"] = receipt

        with self.write_lock:
            self.responses_file.parent.mkdir(parents=True, exist_ok=True)
            with self.responses_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        # NO answer key or condition reveal!
        self._send_json(200, {
            "status": "saved",
            "receipt_id": receipt,
            "n_responses": len(responses),
            "message": "Thank you! Your blinded ratings have been recorded.",
        })


def make_server(pack_dir: pathlib.Path, responses_dir: pathlib.Path, host: str, port: int) -> http.server.ThreadingHTTPServer:
    pub_path = pack_dir / "trials.json"
    if not pub_path.is_file():
        raise FileNotFoundError(f"Missing public pack: {pub_path}")
    pub_pack = json.loads(pub_path.read_text(encoding="utf-8"))
    # Safety check: never allow condition keys in trials.json
    blob = json.dumps(pub_pack)
    for forbidden in ('"arm"', '"dose"', '"student_L', '"upstream_L', '"answer_key"'):
        if forbidden in blob:
            raise RuntimeError(f"SAFETY STOP: forbidden blinding leak {forbidden} found in trials.json!")

    class BoundHandler(StudyHandler):
        pass

    BoundHandler.pack_dir = pack_dir
    BoundHandler.responses_file = responses_dir / "submissions.jsonl"
    BoundHandler.public_pack = pub_pack
    BoundHandler.write_lock = threading.Lock()
    return http.server.ThreadingHTTPServer((host, port), BoundHandler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack-dir", type=pathlib.Path, required=True)
    p.add_argument("--responses-dir", type=pathlib.Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    srv = make_server(args.pack_dir, args.responses_dir, args.host, args.port)
    print(f"[blind_study] serving on http://{args.host}:{args.port} (pack={args.pack_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
