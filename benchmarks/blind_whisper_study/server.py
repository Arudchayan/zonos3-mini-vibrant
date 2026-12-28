"""Lightweight stdlib HTTP server for the blinded whisper listening study.

SECURITY, BLINDING & BALANCED QUOTA ASSIGNMENT:
  - Serves ONLY `static/index.html`, `trials.json` (stripped of condition keys), `audio/*.wav`, and `refs/*.wav`.
  - Loads `answer_key.json` STRICTLY server-side (HTTP 404 enforced for clients!).
  - Builds a verified deterministic 12-listener balanced schedule (seed 20261228):
      * Every listener receives EXACTLY 20 main trials + 4 catch trials = 24 trials.
      * Across 12 listeners: every main item appears EXACTLY 5 times (12*20 = 48*5)
        and every catch item appears EXACTLY 6 times (12*4 = 8*6).
      * Zero (speaker_id, sentence_id) collision between catch and main within any listener.
  - Zero immediate reveal on submission: appends to `responses/submissions.jsonl` with receipt hash.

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
import re
import threading
import urllib.parse
from collections import Counter
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
STATIC_HTML = HERE / "static" / "index.html"
N_SCHEDULE_SLOTS = 12
MAIN_PER_LISTENER = 20
CATCH_PER_LISTENER = 4


def _build_balanced_schedule(
    public_pack: dict[str, Any],
    answer_key: dict[str, Any],
    *,
    n_listeners: int = N_SCHEDULE_SLOTS,
    seed: int = 20261228,
) -> list[list[str]]:
    """Return 12 lists of 24 trial_ids (20 main + 4 catch), verified balanced & collision-free."""
    rng = random.Random(seed)
    t_meta = answer_key["trials"]
    main_ids = sorted(t["trial_id"] for t in public_pack["trials"] if t_meta.get(t["trial_id"], {}).get("kind") == "main")
    catch_ids = sorted(t["trial_id"] for t in public_pack["trials"] if t_meta.get(t["trial_id"], {}).get("kind") == "catch")
    tid_to_item = {tid: t_meta[tid]["item_id"] for tid in main_ids + catch_ids}

    n_main = len(main_ids)
    n_catch = len(catch_ids)
    assert n_main == 48 and n_catch == 8, f"Expected 48 main / 8 catch trials, got {n_main} / {n_catch}"
    assert (n_listeners * CATCH_PER_LISTENER) % n_catch == 0
    assert (n_listeners * MAIN_PER_LISTENER) % n_main == 0
    target_catch_cov = (n_listeners * CATCH_PER_LISTENER) // n_catch  # 6
    target_main_cov = (n_listeners * MAIN_PER_LISTENER) // n_main     # 5

    # 1. Balanced catch assignment (each listener gets 4 distinct catch trials; each catch appears 6x)
    catch_pool = catch_ids * target_catch_cov
    catch_assign: list[list[str]] = [[] for _ in range(n_listeners)]
    for attempt in range(200):
        ok = True
        rem = Counter(catch_ids * target_catch_cov)
        catch_assign = [[] for _ in range(n_listeners)]
        for li in range(n_listeners):
            avail = [cid for cid, c in rem.items() if c > 0]
            if len(avail) < CATCH_PER_LISTENER:
                ok = False
                break
            # Prefer highest remaining count with randomized tie-breaking
            rng.shuffle(avail)
            avail.sort(key=lambda x: -rem[x])
            chosen = avail[:CATCH_PER_LISTENER]
            catch_assign[li] = chosen
            for cid in chosen:
                rem[cid] -= 1
        if ok and all(v == 0 for v in rem.values()):
            break
    else:
        raise RuntimeError("Failed to construct balanced catch schedule")

    # 2. Exact balanced main assignment (tightest catch-colliding items placed FIRST!)
    catch_item_set = {tid_to_item[c] for c in catch_ids}
    ordered_main = (
        [m for m in main_ids if tid_to_item[m] in catch_item_set]
        + [m for m in main_ids if tid_to_item[m] not in catch_item_set]
    )
    main_assign = [[] for _ in range(n_listeners)]
    for _attempt in range(200):
        main_assign = [[] for _ in range(n_listeners)]
        blocked = [{tid_to_item[cid] for cid in catch_assign[li]} for li in range(n_listeners)]
        ok = True
        # Assign constrained items first, then unconstrained items, always balancing listener load
        constrained = ordered_main[: len(catch_item_set)]
        unconstrained = ordered_main[len(catch_item_set) :]
        rng.shuffle(constrained)
        rng.shuffle(unconstrained)
        for mid in constrained + unconstrained:
            item_key = tid_to_item[mid]
            cands = [
                li for li in range(n_listeners)
                if len(main_assign[li]) < MAIN_PER_LISTENER
                and item_key not in blocked[li]
                and mid not in main_assign[li]
            ]
            if len(cands) < target_main_cov:
                ok = False
                break
            rng.shuffle(cands)
            cands.sort(key=lambda li: len(main_assign[li]))
            for li in cands[:target_main_cov]:
                main_assign[li].append(mid)
        if ok and all(len(lst) == MAIN_PER_LISTENER for lst in main_assign):
            break
    else:
        raise RuntimeError("Failed to construct balanced collision-free main schedule")

    # Strict invariants verification
    main_cov = Counter()
    catch_cov = Counter()
    schedule: list[list[str]] = []
    for li in range(n_listeners):
        m_list = main_assign[li]
        c_list = catch_assign[li]
        assert len(m_list) == MAIN_PER_LISTENER and len(set(m_list)) == MAIN_PER_LISTENER
        assert len(c_list) == CATCH_PER_LISTENER and len(set(c_list)) == CATCH_PER_LISTENER
        combined = m_list + c_list
        items_seen = [tid_to_item[t] for t in combined]
        assert len(items_seen) == len(set(items_seen)), f"Collision for slot {li}"
        main_cov.update(m_list)
        catch_cov.update(c_list)
        schedule.append(combined)
    assert all(main_cov[m] == target_main_cov for m in main_ids)
    assert all(catch_cov[c] == target_catch_cov for c in catch_ids)
    return schedule


def _slot_for_listener(listener_id: str) -> int:
    m = re.search(r"(\d+)$", listener_id.strip())
    if m:
        return (int(m.group(1)) - 1) % N_SCHEDULE_SLOTS
    return int(hashlib.sha256(listener_id.encode("utf-8")).hexdigest()[:8], 16) % N_SCHEDULE_SLOTS


def _assign_trials_balanced(
    public_pack: dict[str, Any],
    schedule: list[list[str]],
    listener_id: str,
) -> list[dict[str, Any]]:
    slot = _slot_for_listener(listener_id)
    trial_lookup = {t["trial_id"]: t for t in public_pack["trials"]}
    assigned_ids = list(schedule[slot])
    seed_int = int(hashlib.sha256(f"{listener_id}:{slot}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    rng.shuffle(assigned_ids)
    out = []
    for tid in assigned_ids:
        t = trial_lookup[tid]
        clips = list(t["clips"])
        rng.shuffle(clips)
        out.append({
            "trial_id": t["trial_id"],
            "text": t["text"],
            "ref_url": t["ref_url"],
            "clips": [
                {"slot": chr(ord("A") + idx), "clip_id": c["clip_id"], "url": c["url"]}
                for idx, c in enumerate(clips)
            ],
        })
    return out


class StudyHandler(http.server.BaseHTTPRequestHandler):
    pack_dir: pathlib.Path
    responses_file: pathlib.Path
    public_pack: dict[str, Any]
    schedule: list[list[str]]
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
            assigned = _assign_trials_balanced(self.public_pack, self.schedule, lid)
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

        # Strictly block answer_key.json or any other file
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

        self._send_json(200, {
            "status": "saved",
            "receipt_id": receipt,
            "n_responses": len(responses),
            "message": "Thank you! Your blinded ratings have been recorded.",
        })


def make_server(pack_dir: pathlib.Path, responses_dir: pathlib.Path, host: str, port: int) -> http.server.ThreadingHTTPServer:
    pub_path = pack_dir / "trials.json"
    key_path = pack_dir / "answer_key.json"
    if not pub_path.is_file() or not key_path.is_file():
        raise FileNotFoundError(f"Missing public pack or answer_key under: {pack_dir}")
    pub_pack = json.loads(pub_path.read_text(encoding="utf-8"))
    answer_key = json.loads(key_path.read_text(encoding="utf-8"))
    blob = json.dumps(pub_pack)
    for forbidden in ('"arm"', '"dose"', '"student_L', '"upstream_L', '"answer_key"', '"kind"'):
        if forbidden in blob:
            raise RuntimeError(f"SAFETY STOP: forbidden blinding leak {forbidden} found in trials.json!")
    schedule = _build_balanced_schedule(pub_pack, answer_key)

    class BoundHandler(StudyHandler):
        pass

    BoundHandler.pack_dir = pack_dir
    BoundHandler.responses_file = responses_dir / "submissions.jsonl"
    BoundHandler.public_pack = pub_pack
    BoundHandler.schedule = schedule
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
    print(f"[blind_study] serving balanced 12-slot schedule on http://{args.host}:{args.port} (pack={args.pack_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
