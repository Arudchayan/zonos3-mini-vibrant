"""Unified offline eval-v1 benchmark runner for VoiceAIDecison TTS engines.

Supports:
- zonos3-lean (CPU-only or hybrid --zac-gpu, configurable dead-air compressor, temperature, steer)
- kokoro-int8 (baseline pipeline smoke check)
- Clean EngineAdapter interface for R5 zero-training challengers

Runs strictly offline (zero speaker/mic usage, zero cloud spend).

Example:
    uv run python benchmarks/bench_eval_v1.py --engine zonos3-lean --smoke --run-id r4_fix_check
    uv run python benchmarks/bench_eval_v1.py --engine zonos3-lean --gpu-decoder --subset sweep36 --run-id r4_sw_comp_relaxed --compressor relaxed
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import pathlib
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
import psutil
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from eval_v1_metrics import (  # noqa: E402
    MectVerifier,
    WeSpeakerVerifier,
    WhisperLocalASR,
    compute_babble_or_runaway,
    compute_clause_or_repeat_drop,
    compute_literal_word_retained,
    compute_lufs,
    compute_prosody_features,
    compute_tag_read_aloud,
    compute_ttfa_audible_ms,
    cosine_similarity,
    normalize_lufs,
    resample_audio,
    simulate_playout_120ms,
)
from eval_v1_spec import EVAL_MANIFEST, load_eval_v1, verify_frozen  # noqa: E402
from tag_steer_adapter import apply_tag_steering  # noqa: E402
from utils import ResourceMonitor, compute_wer, percentile  # noqa: E402
from voice_lab.voices import VOICES, stock_dir  # noqa: E402
from voiceai.asr.parakeet import ParakeetTranscribeCppASR  # noqa: E402
from voiceai.config import DEFAULT_BENCH_MODELS, DEFAULT_HEX_PARAKEET  # noqa: E402
from voiceai.tools.policy import scrub_env  # noqa: E402
from voiceai.tts.base import ProsodyParams  # noqa: E402
from voiceai.tts.kokoro import KokoroInt8TTS, _StreamingDeadAirCompressor  # noqa: E402
from voiceai.tts.zonos_server import _BACKBONE_THREADS, _LEAN_EXE  # noqa: E402

_KOKORO_VOICE_MAP = {
    "Savannah_en-American_F_1": "af_heart",
    "Imogen_en-British_F_1": "bf_emma",
    "Jett_en-energetic_M_1": "am_fenrir",
    "Cillian_en-Irish_M_1": "bm_fable",
    "Wyatt_en-American_M_1": "am_adam",
    "Rupert_en-British_M_1": "bm_george",
}

_COMPRESSOR_PRESETS: dict[str, tuple[float, float] | None] = {
    "default": (-45.0, 180.0),
    "relaxed": (-58.0, 500.0),
    "bypass": None,
}

# Smoke slice: 6 prompts (1 per voice, covering all 5 buckets + custom expressive + Wyatt "Okay, stop.")
_SMOKE_IDS = [
    "savannah_01",  # neutral
    "imogen_09",    # expressive (custom)
    "jett_11",      # adversarial (imperative + follow-up)
    "cillian_06",   # expressive (canonical [sigh])
    "wyatt_15",     # short_ack ("Okay, stop.")
    "rupert_18",    # literal_negative ("chuckle")
]

# Sweep36 slice: 6 voices x 6 prompts (neutral #01, expressive canon #05/#06, custom #09, adversarial #11, short_ack #15 & #16)
_SWEEP36_INDICES = {
    "savannah": (1, 6, 9, 11, 15, 16),
    "imogen": (1, 5, 9, 11, 15, 16),
    "jett": (1, 6, 9, 11, 15, 16),
    "cillian": (1, 6, 9, 11, 15, 16),
    "wyatt": (1, 6, 9, 11, 15, 16),
    "rupert": (1, 6, 9, 11, 15, 16),
}
SWEEP36_IDS = [
    f"{short}_{idx:02d}"
    for v in VOICES
    for short in (v.split("_", 1)[0].lower(),)
    for idx in _SWEEP36_INDICES[short]
]


@dataclass
class SynthResult:
    audio: np.ndarray
    sample_rate: int
    ttfa_raw_ms: float
    playable_120ms_ms: float
    playout_stalls: int
    gen_ms: float
    cpu_s: float
    host_cpu_pct: float
    rss_mib: float
    private_mib: float
    eos_runaway: bool = False
    hit_cap: bool = False
    error: str | None = None
    applied_controls: dict[str, float] | None = None


class EngineAdapter(ABC):
    name: str
    pid: int | None = None
    available_controls: list[str] = []

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def synthesize(self, row: dict[str, Any]) -> SynthResult: ...

    @abstractmethod
    def close(self) -> None: ...


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _proc_mem_cpu(pid: int) -> tuple[float, float, float]:
    try:
        p = psutil.Process(pid)
        mi = p.memory_info()
        ct = p.cpu_times()
        rss = mi.rss / (1024 * 1024)
        priv = getattr(mi, "private", mi.rss) / (1024 * 1024)
        cpu = ct.user + ct.system
        return rss, priv, cpu
    except psutil.NoSuchProcess:
        return 0.0, 0.0, 0.0


def _build_compressor(mode: str, sr: int) -> _StreamingDeadAirCompressor | None:
    cfg = _COMPRESSOR_PRESETS[mode]
    if cfg is None:
        return None
    silence_db, target_gap_ms = cfg
    return _StreamingDeadAirCompressor(sr, silence_db=silence_db, target_gap_ms=target_gap_ms)


def _extract_control_ids(payload: Any) -> list[str]:
    """Handle OpenAPI v2 /v2/controls payload ({"directions": {...}}) safely."""
    ids: list[str] = []
    if isinstance(payload, dict):
        directions = payload.get("directions")
        if isinstance(directions, dict):
            return sorted(str(k) for k in directions.keys())
        items = payload.get("controls")
        if items is None and all(isinstance(v, dict) for v in payload.values()):
            return sorted(str(k) for k in payload.keys())
    elif isinstance(payload, list):
        items = payload
    else:
        items = None
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
            elif isinstance(item, str):
                ids.append(item)
    return sorted(set(ids))


_DEFAULT_STEER_CALIBRATION = ROOT_DIR / "benchmarks" / "results" / "steer_v15_report.json"


def _load_steer_calibration(path: pathlib.Path | None) -> tuple[dict[str, Any] | None, str | None]:
    target = path.resolve() if path is not None else _DEFAULT_STEER_CALIBRATION
    if not target.is_file():
        if path is not None:
            raise FileNotFoundError(f"Steer calibration JSON not found: {target}")
        return None, None
    payload = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("calibrations"), dict):
        return payload["calibrations"], str(target)
    if isinstance(payload, dict):
        return payload, str(target)
    raise ValueError(f"Invalid steer calibration JSON (expected object): {target}")


class Zonos3LeanAdapter(EngineAdapter):
    name = "zonos3-lean"

    def __init__(
        self,
        *,
        gpu_decoder: bool = False,
        compressor: str = "default",
        temperature: float = 0.0,
        expressive_temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        repetition_window: int | None = None,
        expressive_repetition_penalty: float | None = None,
        expressive_repetition_window: int | None = None,
        text_normalization: str = "auto",
        strip_trailing_pause: bool = False,
        short_text: str | None = None,
        silence_prefill_frames: int = 1,
        use_steer: bool = False,
        steer_gguf: pathlib.Path | None = None,
        steer_mode: str = "legacy",
        steer_dose_scale: float = 1.0,
        steer_calibration: pathlib.Path | None = None,
        threads: int = _BACKBONE_THREADS,
        backbone_gguf: pathlib.Path | None = None,
        repack_file: pathlib.Path | None = None,
        text_mode: str = "plain",
        seed_offset: int = 0,
    ) -> None:
        self.gpu_decoder = gpu_decoder
        self.compressor_mode = compressor
        self.temperature = temperature
        self.expressive_temperature = expressive_temperature
        self.top_p = top_p
        self.min_p = min_p
        self.repetition_penalty = repetition_penalty
        self.repetition_window = repetition_window
        self.expressive_repetition_penalty = expressive_repetition_penalty
        self.expressive_repetition_window = expressive_repetition_window
        self.text_normalization = text_normalization
        self.strip_trailing_pause = bool(strip_trailing_pause)
        self.short_text = short_text
        self.silence_prefill_frames = silence_prefill_frames
        self.steer_gguf = steer_gguf.resolve() if steer_gguf is not None else None
        self.use_steer = bool(use_steer or self.steer_gguf is not None)
        self.steer_mode = str(steer_mode)
        self.steer_dose_scale = float(steer_dose_scale)
        self.steer_calibration = steer_calibration.resolve() if steer_calibration is not None else None
        if self.steer_mode == "tag_v15":
            self._steer_calibration_data, self._steer_calibration_source = _load_steer_calibration(
                self.steer_calibration
            )
        else:
            self._steer_calibration_data = None
            self._steer_calibration_source = str(self.steer_calibration) if self.steer_calibration else None
        self.threads = threads
        self.backbone_gguf = backbone_gguf.resolve() if backbone_gguf is not None else None
        self.repack_file = repack_file.resolve() if repack_file is not None else None
        self.text_mode = text_mode
        self.seed_offset = int(seed_offset)
        self.repack_cold = False
        self._proc: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._url = ""
        self._token = ""
        self._speakers: dict[str, str] = {}
        self._control_ids: set[str] = set()
        self.available_controls: list[str] = []
        self.pid: int | None = None
        self._log_file = None

    def start(self) -> None:
        port = _free_port()
        self._url = f"http://127.0.0.1:{port}"
        self._token = secrets.token_hex(24)
        folder = DEFAULT_BENCH_MODELS / "zonos3-mini" / "gguf_jarvis"
        model = self.backbone_gguf if self.backbone_gguf is not None else (folder / "backbone-ptq.gguf")
        if not model.is_file():
            raise FileNotFoundError(f"Backbone GGUF not found: {model}")
        decoder = folder / "zac-keep2-q5_k.gguf"
        steer = self.steer_gguf if self.steer_gguf is not None else (folder / "steer.gguf")
        weights = (
            (self.repack_file or model.with_suffix(".experts.bin"))
            if self.backbone_gguf is not None
            else (self.repack_file or _LEAN_EXE.with_name("experts.bin"))
        )
        self.repack_cold = not weights.is_file()
        args = [
            str(_LEAN_EXE),
            str(model),
            "--zac", str(decoder),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--cpu",
            "--batch", "1",
            "--zac-threads", "1",
            "--max", "450",
            "--stream-decode-default", "prefix",
            "--tts-default-voices-dir", str(stock_dir()),
        ]
        if self.use_steer:
            if not steer.is_file():
                raise FileNotFoundError(f"Steer GGUF not found: {steer}")
            args.extend(["--steer", str(steer)])
        if self.gpu_decoder:
            args.append("--zac-gpu")
        env = scrub_env(os.environ.copy())
        env["PATH"] = str(_LEAN_EXE.parent / "bin") + os.pathsep + env.get("PATH", "")
        env.update(
            {
                "ZONOS3_ACCESS_TOKEN": self._token,
                "VOICEAI_ZONOS3_SHORT_KV": "1",
                "VOICEAI_ZONOS3_LAZY_ROWS": "1",
                "VOICEAI_THREADS": str(self.threads),
                "ZAC_THREADS": "6",
                "ZONOS3_SILENCE_PREFILL_FRAMES": str(self.silence_prefill_frames),
            }
        )
        if self.backbone_gguf is not None:
            env["VOICEAI_REPACK_FILE"] = str(weights)
            if weights.is_file():
                env["VOICEAI_REPACK_PREFETCH"] = "1"
            else:
                env["VOICEAI_REPACK_SAVE"] = "1"
        elif weights.is_file():
            env["VOICEAI_REPACK_FILE"] = str(weights)
            env["VOICEAI_REPACK_PREFETCH"] = "1"
        self._log_file = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            args,
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(psutil, "ABOVE_NORMAL_PRIORITY_CLASS", 0),
        )
        self.pid = self._proc.pid
        headers = {"Authorization": f"Bearer {self._token}"}
        self._client = httpx.Client(base_url=self._url, headers=headers, timeout=45.0)
        deadline = time.monotonic() + 45.0
        while True:
            if self._proc.poll() is not None:
                self._log_file.seek(0)
                tail = self._log_file.read().decode("utf-8", "replace")[-1200:]
                raise RuntimeError(f"zonos3-lean exited early: {tail}")
            try:
                r = self._client.get("/v2/health")
                if r.status_code == 200:
                    break
            except Exception:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for zonos3-lean /v2/health")
            time.sleep(0.1)

        sp_resp = self._client.get("/v2/speakers")
        sp_resp.raise_for_status()
        for sp in sp_resp.json().get("speakers", []):
            orig = pathlib.PurePosixPath(str(sp.get("original_name", "")).replace("\\", "/")).stem
            if orig:
                self._speakers[orig] = str(sp["id"])

        try:
            ctrl_resp = self._client.get("/v2/controls")
            if ctrl_resp.status_code == 200:
                self.available_controls = _extract_control_ids(ctrl_resp.json())
                self._control_ids = set(self.available_controls)
        except Exception:
            self.available_controls = []
            self._control_ids = set()

        # Warm up 1 short neutral call so lazy tables / Vulkan shaders aren't counted on clip 1.
        first_sid = self._speakers.get(VOICES[0])
        if first_sid:
            with self._client.stream(
                "POST",
                "/v2/generate",
                json={
                    "text": "Warm up.",
                    "stream": True,
                    "format": "pcm",
                    "language": "en_us",
                    "speaker_embedding_id": first_sid,
                    "speaker_mode": "embedding",
                    "stream_decode": "prefix",
                    "stream_codebooks": 1,
                    "stream_codebooks_scope": "first",
                    "decode_context": False,
                    "silence_prefill_frames": self.silence_prefill_frames,
                    "temperature": self.temperature,
                    "max_tokens": 60,
                },
            ) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"Warmup failed HTTP {r.status_code}: {r.read()[:200]!r}")
                for _ in r.iter_bytes():
                    pass

    def _controls_for(self, row: dict[str, Any]) -> dict[str, float]:
        if not self.use_steer or not self._control_ids:
            return {}
        raw: dict[str, float] = {}
        prosody = row.get("prosody") or {}
        val = float(prosody.get("valence", 0.0))
        aro = float(prosody.get("arousal", 0.0))
        dom = float(prosody.get("dominance", 0.0))
        pace = float(prosody.get("pace", 1.0))
        if abs(val) > 0.05:
            raw["mood.valence"] = round(val * 1.4, 3)
        if abs(aro) > 0.05:
            raw["mood.arousal"] = round(aro * 1.2, 3)
        if abs(dom) > 0.05:
            raw["mood.dominance"] = round(dom * 1.0, 3)
        if abs(pace - 1.0) > 0.01:
            delta = 1.0 - 1.0 / max(0.5, pace)
            dose = max(-1.0, min(1.0, delta / (0.451 if delta < 0 else 0.221)))
            raw["delivery.tempo"] = round(dose, 3)

        hint = row.get("steer_hint")
        if hint == "delivery.whisper":
            raw["delivery.whisper"] = 0.9
        elif hint == "delivery.conversational":
            raw["expressive.expressive"] = 1.2
        elif hint == "mood.happy":
            raw["mood.valence"] = 1.4
            raw["mood.arousal"] = 0.5
        elif hint == "mood.tired":
            raw["mood.arousal"] = -1.0
            raw["mood.valence"] = -0.5
        elif hint == "mood.warm":
            raw["mood.valence"] = 0.8
            raw["expressive.expressive"] = 1.0

        return {k: v for k, v in raw.items() if k in self._control_ids}

    def synthesize(self, row: dict[str, Any]) -> SynthResult:
        assert self._client is not None and self._proc is not None
        sr = 44100
        voice = row["voice"]
        sid = self._speakers.get(voice)
        if not sid:
            raise RuntimeError(f"Speaker not found on zonos3-lean: {voice}")
        text = row["text"] if self.text_mode == "inline" else row["plain_text"]
        if self.strip_trailing_pause and "[" in text:
            text = re.sub(r"(?:\s*\[pause:\s*[\d.]+\s*\])+\s*$", "", text, flags=re.I).strip()
        is_tagged = bool(row.get("tags")) or ("[" in text and "]" in text)
        max_tokens = max(45, min(450, int(18 + max(len(text), 12) * 2.1)))
        req_temp = (
            self.expressive_temperature
            if (self.expressive_temperature is not None and is_tagged)
            else self.temperature
        )
        payload: dict[str, Any] = {
            "text": text,
            "stream": True,
            "format": "pcm",
            "language": "en_us",
            "speaker_embedding_id": sid,
            "speaker_mode": "embedding",
            "stream_decode": "prefix",
            "stream_codebooks": 1,
            "stream_codebooks_scope": "first",
            "decode_context": False,
            "silence_prefill_frames": self.silence_prefill_frames,
            "temperature": req_temp,
            "seed": int(row.get("seed", 20261226)) + int(self.seed_offset),
            "max_tokens": max_tokens,
        }
        if self.top_p is not None:
            payload["top_p"] = float(self.top_p)
        if self.min_p is not None:
            payload["min_p"] = float(self.min_p)
        rep_p = (
            self.expressive_repetition_penalty
            if (self.expressive_repetition_penalty is not None and is_tagged)
            else self.repetition_penalty
        )
        rep_w = (
            self.expressive_repetition_window
            if (self.expressive_repetition_window is not None and is_tagged)
            else self.repetition_window
        )
        if rep_p is not None:
            payload["repetition_penalty"] = float(rep_p)
        if rep_w is not None:
            payload["repetition_window"] = int(rep_w)
        if self.text_normalization == "true":
            payload["text_normalization"] = True
        elif self.text_normalization == "false":
            payload["text_normalization"] = False
        elif self.text_normalization == "auto" and is_tagged and "[pause:" in text.lower():
            # Prevent zonos3-server from reading [pause:0.6] aloud as "zero point six"
            payload["text_normalization"] = False
        if self.short_text:
            payload["short_text"] = self.short_text
        applied_controls: dict[str, float] = {}
        if self.use_steer:
            if self.steer_mode == "tag_v15":
                payload = apply_tag_steering(
                    payload,
                    speaker=voice,
                    calibration=self._steer_calibration_data,
                    available_controls=self._control_ids,
                    dose_scale=self.steer_dose_scale,
                )
                payload.pop("controls_cfg_scale", None)
                applied_controls = dict(payload.get("controls") or {})
            else:
                controls = self._controls_for(row)
                if controls:
                    payload["controls"] = controls
                    applied_controls = dict(controls)

        psutil.cpu_percent()
        _, _, cpu0 = _proc_mem_cpu(self._proc.pid)
        chunks: list[np.ndarray] = []
        chunk_times: list[tuple[float, int]] = []
        pending = bytearray()
        ttfa_raw_ms = 0.0
        t0 = time.perf_counter()
        err: str | None = None
        comp = None
        try:
            with self._client.stream("POST", "/v2/generate", json=payload) as resp:
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", "replace")[:200]
                    err = f"HTTP {resp.status_code}: {body}"
                else:
                    hdr_sr = resp.headers.get("X-Audio-Sample-Rate")
                    if hdr_sr and hdr_sr.isdigit():
                        sr = int(hdr_sr)
                    comp = _build_compressor(self.compressor_mode, sr)
                    for data in resp.iter_raw():
                        if not data:
                            continue
                        pending.extend(data)
                        aligned = (len(pending) // 4) * 4
                        if aligned <= 0:
                            continue
                        pcm = np.frombuffer(bytes(pending[:aligned]), dtype="<f4").copy()
                        del pending[:aligned]
                        if comp is not None:
                            pcm = comp.process(pcm, flush=False)
                        if pcm.size == 0:
                            continue
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        if not chunks:
                            ttfa_raw_ms = elapsed_ms
                        chunks.append(pcm)
                        chunk_times.append((elapsed_ms, int(pcm.size)))
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

        if comp is not None and err is None:
            tail = comp.process(np.empty(0, dtype=np.float32), flush=True)
            if tail.size:
                chunks.append(tail)
                chunk_times.append(((time.perf_counter() - t0) * 1000.0, int(tail.size)))
        gen_ms = (time.perf_counter() - t0) * 1000.0
        host_cpu_pct = float(psutil.cpu_percent())
        rss, priv, cpu1 = _proc_mem_cpu(self._proc.pid)
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        audio_s = audio.size / sr if sr else 0.0
        hit_cap = (audio_s >= ((max_tokens - 9) / 15.0) - 0.15) if max_tokens > 12 else False
        eos_runaway = compute_babble_or_runaway(
            row["plain_text"], "", audio_s, hit_cap, bucket=str(row.get("bucket", ""))
        )
        playable_ms, stalls = simulate_playout_120ms(chunk_times, sr)
        return SynthResult(
            audio=audio,
            sample_rate=sr,
            ttfa_raw_ms=round(ttfa_raw_ms, 2),
            playable_120ms_ms=playable_ms,
            playout_stalls=stalls,
            gen_ms=round(gen_ms, 2),
            cpu_s=round(max(0.0, cpu1 - cpu0), 4),
            host_cpu_pct=round(host_cpu_pct, 1),
            rss_mib=round(rss, 1),
            private_mib=round(priv, 1),
            eos_runaway=eos_runaway,
            hit_cap=hit_cap,
            error=err,
            applied_controls=applied_controls,
        )

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=10)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        self.pid = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


class KokoroAdapter(EngineAdapter):
    name = "kokoro-int8"

    def __init__(self) -> None:
        self._tts: KokoroInt8TTS | None = None
        self.pid = os.getpid()

    def start(self) -> None:
        self._tts = KokoroInt8TTS(
            model_path=DEFAULT_BENCH_MODELS / "kokoro" / "kokoro-v1.0.int8.onnx",
            voices_path=DEFAULT_BENCH_MODELS / "kokoro" / "voices-v1.0.bin",
            voice="af_heart",
        )

        async def _warm() -> None:
            assert self._tts is not None
            async for _ in self._tts.stream_synthesize("Warm up.", ProsodyParams()):
                pass

        asyncio.run(_warm())

    def synthesize(self, row: dict[str, Any]) -> SynthResult:
        assert self._tts is not None
        self._tts.voice = _KOKORO_VOICE_MAP.get(row["voice"], "af_heart")
        p_cfg = row.get("prosody") or {}
        prosody = ProsodyParams(
            valence=float(p_cfg.get("valence", 0.0)),
            arousal=float(p_cfg.get("arousal", 0.0)),
            dominance=float(p_cfg.get("dominance", 0.0)),
            pace=float(p_cfg.get("pace", 1.0)),
        )
        pid = os.getpid()
        psutil.cpu_percent()
        _, _, cpu0 = _proc_mem_cpu(pid)
        chunks: list[np.ndarray] = []
        chunk_times: list[tuple[float, int]] = []
        sr = 24000
        ttfa_raw_ms = 0.0
        t0 = time.perf_counter()

        async def _run() -> None:
            nonlocal sr, ttfa_raw_ms
            assert self._tts is not None
            async for ch in self._tts.stream_synthesize(row["plain_text"], prosody):
                pcm = np.asarray(ch.samples, dtype=np.float32).reshape(-1)
                sr = int(ch.sample_rate)
                if pcm.size == 0:
                    continue
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if not chunks:
                    ttfa_raw_ms = elapsed_ms
                chunks.append(pcm)
                chunk_times.append((elapsed_ms, int(pcm.size)))

        err: str | None = None
        try:
            asyncio.run(_run())
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        gen_ms = (time.perf_counter() - t0) * 1000.0
        host_cpu_pct = float(psutil.cpu_percent())
        rss, priv, cpu1 = _proc_mem_cpu(pid)
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        playable_ms, stalls = simulate_playout_120ms(chunk_times, sr)
        return SynthResult(
            audio=audio,
            sample_rate=sr,
            ttfa_raw_ms=round(ttfa_raw_ms, 2),
            playable_120ms_ms=playable_ms,
            playout_stalls=stalls,
            gen_ms=round(gen_ms, 2),
            cpu_s=round(max(0.0, cpu1 - cpu0), 4),
            host_cpu_pct=round(host_cpu_pct, 1),
            rss_mib=round(rss, 1),
            private_mib=round(priv, 1),
            eos_runaway=False,
            error=err,
        )

    def close(self) -> None:
        self._tts = None


def _select_rows(
    rows: list[dict[str, Any]], *, subset: str, limit: int | None
) -> list[dict[str, Any]]:
    by_id = {r["id"]: r for r in rows}
    if subset == "smoke":
        selected = [by_id[i] for i in _SMOKE_IDS]
    elif subset == "sweep36":
        selected = [by_id[i] for i in SWEEP36_IDS]
    elif subset == "short_ack":
        selected = [r for r in rows if r.get("bucket") == "short_ack"]
    else:
        selected = list(rows)
    return selected[:limit] if limit is not None else selected


# Stratified 18-clip MECT sample (3 per voice: #01 neutral, #05/#06 expressive, #11 adversarial).
_MECT_STRATIFIED_INDICES = {
    "savannah": (1, 6, 11),
    "imogen": (1, 5, 11),
    "jett": (1, 6, 11),
    "cillian": (1, 6, 11),
    "wyatt": (1, 6, 11),
    "rupert": (1, 6, 11),
}
MECT_STRATIFIED_IDS = {
    f"{short}_{idx:02d}"
    for v in VOICES
    for short in (v.split("_", 1)[0].lower(),)
    for idx in _MECT_STRATIFIED_INDICES[short]
}


def _mean_or_none(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(float(np.mean(clean)), 4) if clean else None


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _summarize(results: list[dict[str, Any]], monitor_stats: dict[str, Any] | None = None) -> dict[str, Any]:
    def _is_ok(r: dict[str, Any]) -> bool:
        return not r["error"] and not r["empty_or_silent"]

    ok = [r for r in results if _is_ok(r)]
    all_refs = [r["plain_text"] for r in results]
    ok_refs = [r["plain_text"] for r in ok]
    # Penalized WER includes empty/error clips as "" (100% deletion penalty).
    wer_p = compute_wer(all_refs, [r["hyp_parakeet"] if _is_ok(r) else "" for r in results]) if results else 1.0
    wer_w = compute_wer(all_refs, [r["hyp_whisper"] if _is_ok(r) else "" for r in results]) if results else 1.0
    wer_p_ok = compute_wer(ok_refs, [r["hyp_parakeet"] for r in ok]) if ok else 1.0
    wer_w_ok = compute_wer(ok_refs, [r["hyp_whisper"] for r in ok]) if ok else 1.0
    lit_vals = [r["literal_word_retained"] for r in ok if r["literal_word_retained"] is not None]

    by_voice: dict[str, dict[str, Any]] = {}
    for v in VOICES:
        v_all = [r for r in results if r["voice"] == v]
        if not v_all:
            continue
        v_ok = [r for r in v_all if _is_ok(r)]
        v_all_refs = [r["plain_text"] for r in v_all]
        v_ok_refs = [r["plain_text"] for r in v_ok]
        by_voice[v.split("_", 1)[0]] = {
            "n_total": len(v_all),
            "n_ok": len(v_ok),
            "empty": sum(bool(r["empty_or_silent"]) for r in v_all),
            "eos_runaway": sum(bool(r["eos_runaway"]) for r in v_all),
            "wer_parakeet": compute_wer(v_all_refs, [r["hyp_parakeet"] if _is_ok(r) else "" for r in v_all]),
            "wer_whisper": compute_wer(v_all_refs, [r["hyp_whisper"] if _is_ok(r) else "" for r in v_all]),
            "wer_parakeet_ok_only": compute_wer(v_ok_refs, [r["hyp_parakeet"] for r in v_ok]) if v_ok else 1.0,
            "wer_whisper_ok_only": compute_wer(v_ok_refs, [r["hyp_whisper"] for r in v_ok]) if v_ok else 1.0,
            "sim_mect": _mean_or_none([r["sim_mect"] for r in v_ok]),
            "sim_mect_n": sum(r["sim_mect"] is not None for r in v_ok),
            "sim_independent": round(float(np.mean([r["sim_independent"] for r in v_ok])), 4) if v_ok else 0.0,
            "ttfa_raw_p50_ms": percentile([r["ttfa_raw_ms"] for r in v_ok], 0.5),
            "ttfa_audible_p50_ms": percentile([r["ttfa_audible_ms"] for r in v_ok], 0.5),
            "rtf_p50": percentile([r["rtf"] for r in v_ok], 0.5),
        }

    by_bucket: dict[str, dict[str, Any]] = {}
    for b in ("neutral", "expressive", "adversarial", "short_ack", "literal_negative"):
        b_all = [r for r in results if r["bucket"] == b]
        if not b_all:
            continue
        b_ok = [r for r in b_all if _is_ok(r)]
        b_all_refs = [r["plain_text"] for r in b_all]
        b_ok_refs = [r["plain_text"] for r in b_ok]
        by_bucket[b] = {
            "n_total": len(b_all),
            "n_ok": len(b_ok),
            "empty": sum(bool(r["empty_or_silent"]) for r in b_all),
            "eos_runaway": sum(bool(r["eos_runaway"]) for r in b_all),
            "wer_parakeet": compute_wer(b_all_refs, [r["hyp_parakeet"] if _is_ok(r) else "" for r in b_all]),
            "wer_whisper": compute_wer(b_all_refs, [r["hyp_whisper"] if _is_ok(r) else "" for r in b_all]),
            "wer_parakeet_ok_only": compute_wer(b_ok_refs, [r["hyp_parakeet"] for r in b_ok]) if b_ok else 1.0,
            "wer_whisper_ok_only": compute_wer(b_ok_refs, [r["hyp_whisper"] for r in b_ok]) if b_ok else 1.0,
            "soft_breath_floor_mean": round(float(np.mean([r["soft_breath_floor_ratio"] for r in b_ok])), 5) if b_ok else 0.0,
            "f0_median_hz_mean": _mean_or_none([r.get("f0_median_hz") for r in b_ok]),
            "f0_iqr_semitones_mean": _mean_or_none([r.get("f0_iqr_semitones") for r in b_ok]),
            "rms_dynamic_range_db_mean": _mean_or_none([r.get("rms_dynamic_range_db") for r in b_ok]),
            "spectral_tilt_db_mean": _mean_or_none([r.get("spectral_tilt_db") for r in b_ok]),
            "speaking_rate_wps_mean": _mean_or_none([r.get("speaking_rate_wps") for r in b_ok]),
            "pause_ratio_mean": _mean_or_none([r.get("pause_ratio") for r in b_ok]),
            "quiet_gaps_gt180ms": sum(int(r["quiet_gaps_gt180ms"]) for r in b_ok),
            "quiet_gaps_gt240ms": sum(int(r["quiet_gaps_gt240ms"]) for r in b_ok),
            "quiet_gaps_gt500ms": sum(int(r["quiet_gaps_gt500ms"]) for r in b_ok),
        }

    out: dict[str, Any] = {
        "n_total": len(results),
        "n_ok": len(ok),
        "empty_or_silent": sum(bool(r["empty_or_silent"]) for r in results),
        "eos_runaway": sum(bool(r["eos_runaway"]) for r in results),
        "errors": sum(bool(r["error"]) for r in results),
        "wer_parakeet": wer_p,
        "wer_whisper": wer_w,
        "wer_parakeet_ok_only": wer_p_ok,
        "wer_whisper_ok_only": wer_w_ok,
        "tag_read_aloud": sum(bool(r["tag_read_aloud"]) for r in results),
        "clause_or_repeat_drop": sum(bool(r["clause_or_repeat_drop"]) for r in results),
        "literal_retained": f"{sum(lit_vals)}/{len(lit_vals)}" if lit_vals else "n/a",
        "sim_mect_mean": _mean_or_none([r["sim_mect"] for r in ok]),
        "sim_mect_n": sum(r["sim_mect"] is not None for r in ok),
        "sim_independent_mean": round(float(np.mean([r["sim_independent"] for r in ok])), 4) if ok else 0.0,
        "ttfa_raw_p50_ms": percentile([r["ttfa_raw_ms"] for r in ok], 0.5),
        "ttfa_raw_p95_ms": percentile([r["ttfa_raw_ms"] for r in ok], 0.95),
        "ttfa_audible_p50_ms": percentile([r["ttfa_audible_ms"] for r in ok], 0.5),
        "ttfa_audible_p95_ms": percentile([r["ttfa_audible_ms"] for r in ok], 0.95),
        "playable_120ms_p50_ms": percentile([r["playable_120ms_ms"] for r in ok], 0.5),
        "playable_120ms_p95_ms": percentile([r["playable_120ms_ms"] for r in ok], 0.95),
        "playout_stalls_total": sum(int(r["playout_stalls"]) for r in ok),
        "rtf_p50": percentile([r["rtf"] for r in ok], 0.5),
        "rtf_p95": percentile([r["rtf"] for r in ok], 0.95),
        "cpu_s_per_audio_s_p50": percentile([r["cpu_s_per_audio_s"] for r in ok], 0.5),
        "host_cpu_p50_pct": percentile([r.get("host_cpu_pct", 0.0) for r in ok], 0.5),
        "peak_rss_mib": round(max((r["peak_rss_mib"] for r in results), default=0.0), 1),
        "peak_private_mib": round(max((r["private_mib"] for r in results), default=0.0), 1),
        "soft_breath_floor_mean": round(float(np.mean([r["soft_breath_floor_ratio"] for r in ok])), 5) if ok else 0.0,
        "f0_median_hz_mean": _mean_or_none([r.get("f0_median_hz") for r in ok]),
        "f0_iqr_semitones_mean": _mean_or_none([r.get("f0_iqr_semitones") for r in ok]),
        "rms_dynamic_range_db_mean": _mean_or_none([r.get("rms_dynamic_range_db") for r in ok]),
        "spectral_tilt_db_mean": _mean_or_none([r.get("spectral_tilt_db") for r in ok]),
        "speaking_rate_wps_mean": _mean_or_none([r.get("speaking_rate_wps") for r in ok]),
        "pause_ratio_mean": _mean_or_none([r.get("pause_ratio") for r in ok]),
        "quiet_gaps_gt180ms_total": sum(int(r["quiet_gaps_gt180ms"]) for r in ok),
        "quiet_gaps_gt240ms_total": sum(int(r["quiet_gaps_gt240ms"]) for r in ok),
        "quiet_gaps_gt500ms_total": sum(int(r["quiet_gaps_gt500ms"]) for r in ok),
        "by_voice": by_voice,
        "by_bucket": by_bucket,
    }
    if monitor_stats:
        out["vram_monitor"] = monitor_stats
    return out


def _write_summary_md(path: pathlib.Path, meta: dict[str, Any], summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    vm = summary.get("vram_monitor") or {}
    vram_line = (
        f" · VRAM base/peak/delta/min-free `{vm.get('baseline_vram_mib')}/{vm.get('peak_vram_mib')}/{vm.get('delta_vram_mib')}/{vm.get('min_free_vram_mib')} MiB`"
        f" · WDDM ded/shr `{vm.get('peak_dedicated_mib')}/{vm.get('peak_shared_mib')} MiB` (spill={vm.get('shared_vram_spill')})"
        if vm else ""
    )
    lines = [
        f"# eval-v1 Run: `{meta['run_id']}` ({meta['engine']})",
        "",
        f"- **Timestamp (UTC):** {meta['timestamp_utc']}",
        f"- **Config:** `{json.dumps({k: v for k, v in meta['config'].items() if k != 'available_controls'})}`",
        f"- **Prompts:** {summary['n_ok']}/{summary['n_total']} OK · empty={summary['empty_or_silent']} · runaway={summary['eos_runaway']} · errors={summary['errors']}",
        f"- **Dual WER:** Parakeet `{summary['wer_parakeet']:.4f}` · Whisper `{summary['wer_whisper']:.4f}` · tag_leak={summary['tag_read_aloud']} · drops={summary['clause_or_repeat_drop']} · literal={summary['literal_retained']}",
        f"- **Speaker sim (mean):** MECT `{_fmt_opt(summary['sim_mect_mean'])}` (n={summary['sim_mect_n']}) · WeSpeaker `{summary['sim_independent_mean']:.4f}`",
        f"- **Latency (p50/p95):** raw TTFA `{summary['ttfa_raw_p50_ms']}/{summary['ttfa_raw_p95_ms']} ms` · audible TTFA `{summary['ttfa_audible_p50_ms']}/{summary['ttfa_audible_p95_ms']} ms` · playable 120 ms `{summary['playable_120ms_p50_ms']}/{summary['playable_120ms_p95_ms']} ms` · stalls={summary['playout_stalls_total']}",
        f"- **Compute:** RTF p50/p95 `{summary['rtf_p50']}/{summary['rtf_p95']}` · CPU s/audio s p50 `{summary['cpu_s_per_audio_s_p50']}` · host CPU p50 `{summary.get('host_cpu_p50_pct', 0)}%` · peak RSS `{summary['peak_rss_mib']} MiB` · peak private `{summary['peak_private_mib']} MiB`{vram_line}",
        f"- **Breath floor ratio (mean):** `{summary['soft_breath_floor_mean']}` · quiet gaps >180/240/500 ms: `{summary['quiet_gaps_gt180ms_total']}/{summary['quiet_gaps_gt240ms_total']}/{summary['quiet_gaps_gt500ms_total']}`",
        "",
        "## By Voice",
        "",
        "| Voice | OK | Empty | Runaway | WER (P/W) | MECT | WeSpk | TTFA raw/aud p50 | RTF p50 |",
        "|---|---:|---:|---:|---|---:|---:|---|---:|",
    ]
    for vname, vs in summary.get("by_voice", {}).items():
        lines.append(
            f"| {vname} | {vs['n_ok']}/{vs['n_total']} | {vs['empty']} | {vs['eos_runaway']} | "
            f"{vs['wer_parakeet']:.4f}/{vs['wer_whisper']:.4f} | {_fmt_opt(vs['sim_mect'])} | {vs['sim_independent']:.4f} | "
            f"{vs['ttfa_raw_p50_ms']:.0f}/{vs['ttfa_audible_p50_ms']:.0f} ms | {vs['rtf_p50']:.2f} |"
        )
    lines.extend([
        "",
        "## By Bucket",
        "",
        "| Bucket | OK | Empty | Runaway | WER (P/W) | Breath floor | Gaps >180/240/500 |",
        "|---|---:|---:|---:|---|---:|---|",
    ])
    for bname, bs in summary.get("by_bucket", {}).items():
        lines.append(
            f"| {bname} | {bs['n_ok']}/{bs['n_total']} | {bs['empty']} | {bs['eos_runaway']} | "
            f"{bs['wer_parakeet']:.4f}/{bs['wer_whisper']:.4f} | {bs['soft_breath_floor_mean']:.5f} | "
            f"{bs['quiet_gaps_gt180ms']}/{bs['quiet_gaps_gt240ms']}/{bs['quiet_gaps_gt500ms']} |"
        )
    lines.extend([
        "",
        "## Per-Clip Details",
        "",
        "| ID | Voice | Bucket | Dur (s) | TTFA raw/aud (ms) | RTF | WER (P/W) | MECT | WeSpk | LUFS | Breath | Flags |",
        "|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---|",
    ])
    for r in rows:
        flags = []
        if r["error"]:
            flags.append("ERR")
        if r["empty_or_silent"]:
            flags.append("EMPTY")
        if r["eos_runaway"]:
            flags.append("EOS")
        if r["tag_read_aloud"]:
            flags.append("TAG")
        if r["clause_or_repeat_drop"]:
            flags.append("DROP")
        if r["literal_word_retained"] is False:
            flags.append("LIT")
        lines.append(
            f"| {r['id']} | {r['voice'].split('_')[0]} | {r['bucket']} | {r['audio_s']:.2f} | "
            f"{r['ttfa_raw_ms']:.0f}/{r['ttfa_audible_ms']:.0f} | {r['rtf']:.2f} | "
            f"{r['wer_parakeet']:.2f}/{r['wer_whisper']:.2f} | {_fmt_opt(r['sim_mect'], 3)} | "
            f"{r['sim_independent']:.3f} | {r['lufs']} | {r['soft_breath_floor_ratio']:.3f} | "
            f"{','.join(flags) or 'ok'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    frozen = verify_frozen()
    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    all_rows = load_eval_v1()
    subset = "smoke" if args.smoke else args.subset
    selected = _select_rows(all_rows, subset=subset, limit=args.limit)

    run_dir = RUNS_DIR / args.run_id
    raw_dir = run_dir / "raw"
    norm_dir = run_dir / "norm"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory already exists and is non-empty: {run_dir}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    resolved_text_mode = (
        ("inline" if args.backbone_gguf is not None else "plain")
        if args.text_mode == "auto"
        else args.text_mode
    )
    if args.engine == "zonos3-lean":
        adapter: EngineAdapter = Zonos3LeanAdapter(
            gpu_decoder=args.gpu_decoder,
            compressor=args.compressor,
            temperature=args.temperature,
            expressive_temperature=args.expressive_temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            repetition_window=args.repetition_window,
            expressive_repetition_penalty=args.expressive_repetition_penalty,
            expressive_repetition_window=args.expressive_repetition_window,
            text_normalization=args.text_normalization,
            strip_trailing_pause=args.strip_trailing_pause,
            short_text=args.short_text,
            silence_prefill_frames=args.silence_prefill,
            use_steer=bool(args.steer or args.steer_gguf is not None),
            steer_gguf=args.steer_gguf,
            steer_mode=args.steer_mode,
            steer_dose_scale=args.steer_dose_scale,
            steer_calibration=args.steer_calibration,
            backbone_gguf=args.backbone_gguf,
            repack_file=args.repack_file,
            text_mode=resolved_text_mode,
            seed_offset=args.seed_offset,
        )
    elif args.engine == "kokoro-int8":
        adapter = KokoroAdapter()
    elif args.engine in ("supertonic3", "tiny-speech", "ming3-gguf", "lure-turbo"):
        from r5_adapters import create_r5_adapter

        adapter = create_r5_adapter(
            args.engine,
            EngineAdapter=EngineAdapter,
            SynthResult=SynthResult,
            simulate_playout_120ms=simulate_playout_120ms,
            backend=args.backend,
            ming_clone_mode=args.ming_clone_mode,
            lure_clone_mode=args.lure_clone_mode,
        )
    else:
        raise ValueError(f"Unsupported engine: {args.engine}")

    parakeet_holder: subprocess.Popen[str] | None = None
    synth_outputs: list[tuple[dict[str, Any], SynthResult, pathlib.Path, pathlib.Path]] = []
    peak_rss_mib = 0.0
    monitor = ResourceMonitor(interval_s=0.15)
    monitor_stats: dict[str, Any] = {}
    if args.with_gpu_parakeet:
        print(f"[{args.run_id}] Mode A: launching resident GPU Parakeet ASR (vulkan)...", flush=True)
        holder_code = (
            "import sys, time, numpy as np; sys.path.insert(0, r'" + str(ROOT_DIR / "src") + "'); "
            "from voiceai.asr.parakeet import ParakeetTranscribeCppASR; "
            "from voiceai.config import DEFAULT_HEX_PARAKEET; "
            "asr = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend='vulkan', n_threads=4); "
            "asr._transcribe_blocking(np.zeros(16000, dtype=np.float32)); "
            "print('PARAKEET_READY', flush=True); "
            "sys.stdin.readline()"
        )
        parakeet_holder = subprocess.Popen(
            [sys.executable, "-u", "-c", holder_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert parakeet_holder.stdout is not None
        deadline = time.monotonic() + 45.0
        ready = False
        while time.monotonic() < deadline:
            if parakeet_holder.poll() is not None:
                rest = parakeet_holder.stdout.read()
                raise RuntimeError(f"Mode A GPU Parakeet exited early: {rest[-800:]}")
            line = parakeet_holder.stdout.readline()
            if "PARAKEET_READY" in line:
                ready = True
                break
        if not ready:
            parakeet_holder.terminate()
            raise TimeoutError("Timed out loading Mode A GPU Parakeet ASR")
        monitor.add_pid(parakeet_holder.pid)
        print(f"[{args.run_id}] Mode A GPU Parakeet resident (pid={parakeet_holder.pid}).", flush=True)

    print(f"[{args.run_id}] Starting {args.engine} ({subset}, n={len(selected)})...", flush=True)
    try:
        monitor.start()
        adapter.start()
        if adapter.pid:
            monitor.add_pid(adapter.pid)
        for idx, row in enumerate(selected, 1):
            res = adapter.synthesize(row)
            peak_rss_mib = max(peak_rss_mib, res.rss_mib)
            raw_path = raw_dir / f"{row['id']}.wav"
            norm_path = norm_dir / f"{row['id']}.wav"
            if res.audio.size > 0:
                sf.write(raw_path, np.clip(res.audio, -1.0, 1.0), res.sample_rate, subtype="PCM_16")
                norm_pcm = normalize_lufs(res.audio, res.sample_rate, target_lufs=-23.0)
                sf.write(norm_path, norm_pcm, res.sample_rate, subtype="PCM_16")
            synth_outputs.append((row, res, raw_path, norm_path))
            dur = round(res.audio.size / res.sample_rate, 2) if res.sample_rate else 0.0
            print(f"  [{idx}/{len(selected)}] {row['id']} ({dur}s, ttfa={res.ttfa_raw_ms:.0f}ms, rtf={round((res.gen_ms/1000)/dur, 2) if dur else 0}, stalls={res.playout_stalls}{', ERR=' + res.error[:80] if res.error else ''})", flush=True)
    finally:
        monitor_stats = monitor.stop()
        adapter.close()
        if parakeet_holder is not None and parakeet_holder.poll() is None:
            try:
                if parakeet_holder.stdin:
                    parakeet_holder.stdin.write("\n")
                    parakeet_holder.stdin.flush()
                parakeet_holder.wait(timeout=5)
            except Exception:
                try:
                    parakeet_holder.kill()
                except Exception:
                    pass

    cfg = {
        "engine": args.engine,
        "subset": subset,
        "backend": args.backend,
        "coexistence_mode": "mode_a_gpu_parakeet" if args.with_gpu_parakeet else "mode_b_cpu_parakeet",
        "ming_clone_mode": args.ming_clone_mode if args.engine == "ming3-gguf" else None,
        "lure_clone_mode": args.lure_clone_mode if args.engine == "lure-turbo" else None,
        "gpu_decoder": args.gpu_decoder,
        "compressor": args.compressor,
        "temperature": args.temperature,
        "expressive_temperature": args.expressive_temperature,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "repetition_penalty": args.repetition_penalty,
        "repetition_window": args.repetition_window,
        "expressive_repetition_penalty": args.expressive_repetition_penalty,
        "expressive_repetition_window": args.expressive_repetition_window,
        "text_normalization": args.text_normalization,
        "strip_trailing_pause": args.strip_trailing_pause,
        "short_text": args.short_text,
        "silence_prefill": args.silence_prefill,
        "steer": bool(args.steer or args.steer_gguf is not None),
        "steer_gguf": str(args.steer_gguf.resolve()) if args.steer_gguf else None,
        "steer_mode": args.steer_mode,
        "steer_dose_scale": args.steer_dose_scale,
        "steer_calibration": getattr(adapter, "_steer_calibration_source", None),
        "text_mode": resolved_text_mode,
        "seed_offset": args.seed_offset,
        "backbone_gguf": str(args.backbone_gguf) if args.backbone_gguf else None,
        "repack_file": str(args.repack_file) if args.repack_file else None,
        "repack_cold": bool(getattr(adapter, "repack_cold", False)),
        "mect_mode": args.mect_mode,
        "limit": args.limit,
        "available_controls": list(getattr(adapter, "available_controls", [])),
    }

    # Checkpoint synthesis metrics to disk before offline scoring.
    synth_ckpt = [
        {
            "id": row["id"],
            "raw_wav": str(raw_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "norm_wav": str(norm_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sample_rate": res.sample_rate,
            "ttfa_raw_ms": res.ttfa_raw_ms,
            "playable_120ms_ms": res.playable_120ms_ms,
            "playout_stalls": res.playout_stalls,
            "gen_ms": res.gen_ms,
            "cpu_s": res.cpu_s,
            "host_cpu_pct": res.host_cpu_pct,
            "rss_mib": res.rss_mib,
            "private_mib": res.private_mib,
            "eos_runaway": res.eos_runaway,
            "controls": dict(res.applied_controls or {}),
            "error": res.error,
        }
        for row, res, raw_path, norm_path in synth_outputs
    ]
    (run_dir / "synth_raw.json").write_text(
        json.dumps({"config": cfg, "vram_monitor": monitor_stats, "peak_rss_mib": round(peak_rss_mib, 1), "clips": synth_ckpt}, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"[{args.run_id}] Scoring dual ASR, speaker similarity (mect={args.mect_mode}), and acoustics...", flush=True)
    parakeet = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend="cpu", n_threads=4)
    whisper = WhisperLocalASR(cpu_threads=2)
    wespeaker = WeSpeakerVerifier()
    mect = MectVerifier() if args.mect_mode != "none" else None

    ref_mect: dict[str, np.ndarray] = {}
    ref_wesp: dict[str, np.ndarray] = {}
    for voice in {r["voice"] for r, _, _, _ in synth_outputs}:
        if mect is not None:
            ref_mect[voice] = np.load(stock_dir() / f"{voice}.embedding.npy", allow_pickle=False).astype(np.float32)
        ref_wesp[voice] = wespeaker.embed_file(ROOT_DIR / manifest["voices"][voice]["ref_wav"])

    records: list[dict[str, Any]] = []
    for row, res, raw_path, norm_path in synth_outputs:
        sr = res.sample_rate
        audio = res.audio
        audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        empty = bool(res.error or audio.size == 0 or peak < 0.001)
        run_mect = (
            mect is not None
            and (args.mect_mode == "all" or row["id"] in MECT_STRATIFIED_IDS)
        )
        if not empty:
            hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
            hyp_w = whisper.transcribe(audio, sr)
            wer_p = compute_wer([row["plain_text"]], [hyp_p])
            wer_w = compute_wer([row["plain_text"]], [hyp_w])
            sim_m: float | None = (
                round(cosine_similarity(mect.embed_file(raw_path), ref_mect[row["voice"]]), 4)
                if run_mect and mect is not None else None
            )
            sim_w = round(cosine_similarity(wespeaker.embed(audio, sr), ref_wesp[row["voice"]]), 4)
            lufs_val = compute_lufs(audio, sr)
            prosody = compute_prosody_features(audio, sr, row["plain_text"])
            gaps = prosody["quiet_gaps_norm"]
            breath_ratio = prosody["breath_floor_norm"]
            ttfa_aud = compute_ttfa_audible_ms(audio, sr, res.ttfa_raw_ms)
            dc_offset = round(float(np.mean(audio)), 6)
            clipped = int(np.sum(np.abs(audio) >= 0.999))
            tag_leak = compute_tag_read_aloud(row["tags"], row["plain_text"], hyp_p, hyp_w)
            lit_ok = compute_literal_word_retained(row["target_literal_words"], hyp_p, hyp_w)
            drop = compute_clause_or_repeat_drop(row["plain_text"], hyp_p) or compute_clause_or_repeat_drop(
                row["plain_text"], hyp_w
            )
            eos_flag = bool(
                res.eos_runaway
                or compute_babble_or_runaway(
                    row["plain_text"], hyp_w, audio_s, res.hit_cap,
                    bucket=row["bucket"], hyp_p=hyp_p, audio=audio, sr=sr,
                )
            )
        else:
            hyp_p = hyp_w = ""
            wer_p = wer_w = 1.0
            sim_m = None
            sim_w = 0.0
            lufs_val = None
            prosody = {
                "f0_median_hz": None,
                "f0_iqr_semitones": None,
                "rms_dynamic_range_db": 0.0,
                "spectral_tilt_db": 0.0,
                "speaking_rate_wps": 0.0,
                "pause_ratio": 0.0,
            }
            gaps = {"gt180ms": 0, "gt240ms": 0, "gt500ms": 0}
            ttfa_aud = 0.0
            breath_ratio = 0.0
            dc_offset = 0.0
            clipped = 0
            tag_leak = False
            lit_ok = False if row["target_literal_words"] else None
            drop = True
            eos_flag = bool(res.eos_runaway)

        rtf = round((res.gen_ms / 1000.0) / audio_s, 4) if audio_s > 0 else 0.0
        cpu_ratio = round(res.cpu_s / audio_s, 4) if audio_s > 0 else 0.0
        records.append(
            {
                "id": row["id"],
                "voice": row["voice"],
                "bucket": row["bucket"],
                "custom": row["custom"],
                "text": row["text"],
                "plain_text": row["plain_text"],
                "sample_rate": sr,
                "raw_wav": str(raw_path.relative_to(ROOT_DIR)).replace("\\", "/"),
                "norm_wav": str(norm_path.relative_to(ROOT_DIR)).replace("\\", "/"),
                "audio_s": audio_s,
                "ttfa_raw_ms": res.ttfa_raw_ms,
                "ttfa_audible_ms": ttfa_aud,
                "playable_120ms_ms": res.playable_120ms_ms,
                "playout_stalls": res.playout_stalls,
                "gen_ms": res.gen_ms,
                "rtf": rtf,
                "cpu_s_per_audio_s": cpu_ratio,
                "host_cpu_pct": res.host_cpu_pct,
                "rss_mib": res.rss_mib,
                "private_mib": res.private_mib,
                "peak_rss_mib": round(peak_rss_mib, 1),
                "wer_parakeet": wer_p,
                "wer_whisper": wer_w,
                "hyp_parakeet": hyp_p,
                "hyp_whisper": hyp_w,
                "empty_or_silent": empty,
                "eos_runaway": eos_flag,
                "tag_read_aloud": tag_leak,
                "literal_word_retained": lit_ok,
                "clause_or_repeat_drop": drop,
                "sim_mect": sim_m,
                "sim_independent": sim_w,
                "lufs": lufs_val,
                "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-9)), 2) if not empty else -180.0,
                "clipped_samples": clipped,
                "dc_offset": dc_offset,
                "soft_breath_floor_ratio": breath_ratio,
                "f0_median_hz": prosody["f0_median_hz"],
                "f0_iqr_semitones": prosody["f0_iqr_semitones"],
                "rms_dynamic_range_db": prosody["rms_dynamic_range_db"],
                "spectral_tilt_db": prosody["spectral_tilt_db"],
                "speaking_rate_wps": prosody["speaking_rate_wps"],
                "pause_ratio": prosody["pause_ratio"],
                "quiet_gaps_gt180ms": gaps["gt180ms"],
                "quiet_gaps_gt240ms": gaps["gt240ms"],
                "quiet_gaps_gt500ms": gaps["gt500ms"],
                "controls": dict(res.applied_controls or {}),
                "error": res.error,
            }
        )

    summary = _summarize(records, monitor_stats=monitor_stats)
    meta = {
        "schema": "voiceai.eval_v1_run/2",
        "run_id": args.run_id,
        "engine": args.engine,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_v1_sha256": frozen["eval_v1_sha256"],
        "config": cfg,
    }
    payload = {"meta": meta, "summary": summary, "results": records}
    (run_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_summary_md(run_dir / "summary.md", meta, summary, records)
    print(f"[{args.run_id}] Done -> {run_dir / 'summary.md'}", flush=True)
    compact = {k: v for k, v in summary.items() if k not in ("by_voice", "by_bucket")}
    print(json.dumps(compact, indent=2), flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--engine",
        required=True,
        choices=("zonos3-lean", "kokoro-int8", "supertonic3", "tiny-speech", "ming3-gguf", "lure-turbo"),
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--backend", choices=("cuda", "vulkan", "cpu"), default="cuda")
    p.add_argument("--with-gpu-parakeet", action="store_true", help="Mode A: keep GPU Parakeet Vulkan resident during TTS.")
    p.add_argument("--ming-clone-mode", choices=("icl", "spk"), default="icl")
    p.add_argument("--lure-clone-mode", choices=("icl", "xvec"), default="icl")
    p.add_argument("--smoke", action="store_true", help="Alias for --subset smoke.")
    p.add_argument("--subset", choices=("all", "smoke", "sweep36", "short_ack"), default="all")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--gpu-decoder", action="store_true", help="Enable --zac-gpu on zonos3-lean.")
    p.add_argument("--compressor", choices=tuple(_COMPRESSOR_PRESETS), default="default")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--expressive-temperature", type=float, default=None, help="Override temperature when inline tags are present.")
    p.add_argument("--top-p", type=float, default=None, help="Explicit top_p override for zonos3-lean.")
    p.add_argument("--min-p", type=float, default=None, help="Explicit min_p override for zonos3-lean.")
    p.add_argument("--repetition-penalty", type=float, default=None, help="Override zonos3-lean generation.json default rep_penalty=2.4.")
    p.add_argument("--repetition-window", type=int, default=None, help="Override zonos3-lean generation.json default rep_window=96.")
    p.add_argument("--expressive-repetition-penalty", type=float, default=None, help="Tagged-prompt repetition_penalty override.")
    p.add_argument("--expressive-repetition-window", type=int, default=None, help="Tagged-prompt repetition_window override.")
    p.add_argument("--text-normalization", choices=("auto", "true", "false"), default="auto", help="Text norm mode (auto disables when [pause:] present).")
    p.add_argument("--strip-trailing-pause", action="store_true", help="Strip trailing [pause:0.x] at end of utterance.")
    p.add_argument("--short-text", choices=("auto", "off"), default=None)
    p.add_argument("--silence-prefill", "--silence-prefill-frames", dest="silence_prefill", type=int, default=1)
    p.add_argument("--steer", action="store_true", help="Apply prosody + steer_hint controls on zonos3-lean.")
    p.add_argument("--steer-gguf", type=pathlib.Path, default=None, help="Override steer GGUF path on zonos3-lean (enables --steer).")
    p.add_argument("--steer-mode", choices=("legacy", "tag_v15"), default="legacy", help="Steering mode on zonos3-lean.")
    p.add_argument("--steer-dose-scale", type=float, default=1.0, help="Global dose multiplier for tag_v15 steering.")
    p.add_argument("--steer-calibration", type=pathlib.Path, default=None, help="Optional calibration JSON for tag_v15 steering.")
    p.add_argument("--text-mode", choices=("auto", "plain", "inline"), default="auto", help="Text field sent to zonos3-lean (auto -> inline with --backbone-gguf, plain otherwise).")
    p.add_argument("--seed-offset", type=int, default=0, help="Integer offset added to each clip's frozen seed.")
    p.add_argument("--backbone-gguf", type=pathlib.Path, default=None, help="Override backbone GGUF path on zonos3-lean.")
    p.add_argument("--repack-file", type=pathlib.Path, default=None, help="Override experts.bin repack path on zonos3-lean.")
    p.add_argument("--mect-mode", choices=("all", "stratified", "none"), default="stratified")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
