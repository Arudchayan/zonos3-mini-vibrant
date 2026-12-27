"""Modal L4 5-Direction 61B Acting Pack Extractor + GGUF Compiler (`steer_v15.gguf`).

Extracts 5 speaker-centered teacher-forced AttnRes (`attn_out_9`, source_index=19, dim=1024)
steering directions directly from V1.5 (`v15-model.safetensors`) over deduplicated 61B raw
ZAC-1 codes (`/vol/processed/v15_synth_balanced.pt`) with inline `[tag]` markers STRIPPED
from the text prompt so hidden deltas capture pure acoustic acting style rather than tag tokens.

Directions (2 sets, matching Zyphra `directions.py` mean-difference convention):
  1. `expressive.61b_acting`   — all tagged expressive clips minus neutral, speaker-centered
  2. `delivery.whisper`        — pure `[whisper]` / whisper-cue clips minus neutral, speaker-centered
  3. `delivery.urgent_shout`   — urgent/shout/commanding cues + `!` high-arousal clips minus neutral
  4. `delivery.irony_warm`     — irony/dry/warm/calm/reassuring custom cues minus neutral
  5. `delivery.paralinguistic` — `[sigh]`/`[laugh]`/`[chuckle]`/`[gasp]` clips minus neutral

Prompt conditioning follows Zyphra's `ears_styles_mect60k_x10/manifest.json`:
  `speaker_row=no, condition_rows=3:unknown`, `source_index=19` (`L9.attn`), `center="speaker"`.

Usage:
    uvx --from modal modal run distill/modal_extract_steer_v15.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from collections import Counter
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-steer-v15"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
MINI_REPO = "Zyphra/ZONOS3-Mini"
L4_HOURLY_USD = 0.80
SOURCE_LAYER = 9
SOURCE_INDEX = 2 * SOURCE_LAYER + 1  # 19 = L9.attn
SEED = 20261227

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Reuses the exact cached image recipe from distill/modal_v15_train_export.py (zero slow rebuilds).
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1",
        "pip install --no-cache-dir "
        "'fla-core==0.5.2' "
        "'huggingface-hub>=0.36' "
        "'numpy<2.5' "
        "'pyarrow>=21' "
        "'scipy>=1.14' "
        "'soundfile>=0.13' "
        "'soxr>=0.5' "
        "'tokenizers>=0.21,<1.0' "
        "'transformers>=4.48' "
        "'safetensors' "
        "'dion @ git+https://github.com/microsoft/dion.git@dd6c02f5173dc43cc7a0974535d7011a74bda494' "
        "pyyaml omegaconf einops",
        "pip install --no-cache-dir --no-deps "
        "'zonos3 @ git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model'",
        "git clone --depth 1 https://github.com/Zyphra/ZONOS3_finetuning.git /opt/ZONOS3_finetuning",
        "pip install --no-cache-dir 'tokenizers>=0.21,<1.0'",
    )
    .pip_install("gguf==0.19.0")
    .run_commands("git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git /opt/ZONOS3-Mini")
)

app = modal.App(APP_NAME)

_TAG_RE = re.compile(r"\[[^\]]+\]")
_PAUSE_TAG_RE = re.compile(r"^\[pause\s*:[^\]]*\]$", re.I)
_WS_RE = re.compile(r"\s+")

_PARALING_TAGS = frozenset({"[sigh]", "[laugh]", "[laughter]", "[chuckle]", "[gasp]"})
_WHISPER_RE = re.compile(r"\b(?:whisper|whispering)\b")
_QUIET_EXCL_RE = re.compile(
    r"\b(?:whisper|whispering|hushed|murmur|quiet|quietly|soft|softly|calm|gentle|gently|"
    r"sleepy|tired|soothing|fragile|wistful|solemn)\b"
)
_URGENT_RE = re.compile(
    r"\b(?:urgent|urgency|shout|commanding|warning|rushing|impatient|determined|excited|"
    r"animated|blunt|plea|sharp|brisk|frustrated|sudden)\b"
)
_IRONY_WARM_RE = re.compile(
    r"\b(?:irony|ironic|dry|wry|deadpan|skeptical|sarcastic|amused|composed|poise|candid|"
    r"breezy|thoughtful|warm|warmth|calm|gentle|gently|comforting|tender|smiling|reassuring|"
    r"soothing|patient|encouraging|nostalgic|storyteller|empathetic|wistful|relieved|proud|"
    r"sleepy|matter-of-fact|grateful|playful|teasing)\b"
)

# Sensible initial VoiceAI calibration doses (per zonos3-steer.h:4-6, client-applied via /v2/controls).
VOICEAI_DELIVERY_CALIBRATION = {
    "global_default": 1.0,
    "default": {
        "whisper": 1.0,
        "urgent_shout": 1.0,
        "irony_warm": 0.9,
        "paralinguistic": 0.9,
    },
    "by_speaker": {
        "Savannah_en-American_F_1": {"whisper": 0.95, "urgent_shout": 1.0, "irony_warm": 0.9, "paralinguistic": 0.9},
        "Imogen_en-British_F_1": {"whisper": 1.0, "urgent_shout": 1.0, "irony_warm": 0.95, "paralinguistic": 0.9},
        "Jett_en-energetic_M_1": {"whisper": 1.05, "urgent_shout": 0.9, "irony_warm": 0.85, "paralinguistic": 0.85},
        "Cillian_en-Irish_M_1": {"whisper": 1.15, "urgent_shout": 1.05, "irony_warm": 0.9, "paralinguistic": 0.95},
        "Wyatt_en-American_M_1": {"whisper": 1.25, "urgent_shout": 1.1, "irony_warm": 0.9, "paralinguistic": 1.0},
        "Rupert_en-British_M_1": {"whisper": 1.1, "urgent_shout": 1.0, "irony_warm": 0.95, "paralinguistic": 0.95},
    },
}

VOICEAI_EXPRESSIVE_CALIBRATION = {
    "global_default": 0.85,
    "default": {"61b_acting": 0.85},
    "by_speaker": {
        "Savannah_en-American_F_1": {"61b_acting": 0.85},
        "Imogen_en-British_F_1": {"61b_acting": 0.85},
        "Jett_en-energetic_M_1": {"61b_acting": 0.80},
        "Cillian_en-Irish_M_1": {"61b_acting": 0.90},
        "Wyatt_en-American_M_1": {"61b_acting": 0.95},
        "Rupert_en-British_M_1": {"61b_acting": 0.90},
    },
}


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_tags(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _classify_clip(text: str, duration_s: float) -> tuple[str, set[str], list[str]]:
    """Return (plain_text, classes, non_pause_tags) for a deduplicated 61B clip.

    Classes can include:
      - 'neutral' (baseline for speaker-centering)
      - 'expressive.61b_acting'
      - 'delivery.whisper'
      - 'delivery.urgent_shout'
      - 'delivery.irony_warm'
      - 'delivery.paralinguistic'
    """
    raw_tags = _TAG_RE.findall(text)
    acting_tags = [t.strip() for t in raw_tags if not _PAUSE_TAG_RE.match(t.strip())]
    plain = _strip_tags(text)
    words = plain.split()
    classes: set[str] = set()

    if not plain or duration_s < 0.35:
        return plain, classes, acting_tags

    if not raw_tags:
        # Clean untagged neutral vs untagged high-arousal exclamation (!).
        has_excl = "!" in plain
        digit_cnt = len(re.findall(r"\d", plain))
        if has_excl and len(words) >= 4:
            classes.add("delivery.urgent_shout")
        elif len(words) >= 5 and duration_s >= 1.5 and digit_cnt < 2 and not has_excl:
            classes.add("neutral")
        return plain, classes, acting_tags

    if not acting_tags:
        # Pause-only tag (e.g., [pause:0.5]) — neither neutral nor pure acting style.
        return plain, classes, acting_tags

    # Every tagged acting clip belongs to expressive.61b_acting.
    classes.add("expressive.61b_acting")

    # Exclude multi-mood shift arcs (2+ distinct acting tags in one clip) from pure style vectors
    # so the second half's opposing mood never dilutes a pure style direction.
    uniq_acting = {t.lower() for t in acting_tags}
    if len(uniq_acting) != 1:
        return plain, classes, acting_tags

    tag_l = next(iter(uniq_acting))
    inner = tag_l[1:-1].strip()
    is_quiet = bool(_QUIET_EXCL_RE.search(inner))

    if _WHISPER_RE.search(inner):
        classes.add("delivery.whisper")
    elif tag_l in _PARALING_TAGS:
        classes.add("delivery.paralinguistic")
    else:
        if (_URGENT_RE.search(inner) or "!" in plain) and not is_quiet:
            classes.add("delivery.urgent_shout")
        if _IRONY_WARM_RE.search(inner) and not re.search(r"\b(?:whisper|whispering|hushed|murmur)\b", inner):
            classes.add("delivery.irony_warm")

    return plain, classes, acting_tags


@app.function(
    image=train_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: vol},
)
def extract_steer_v15() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from zonos3.reference.lm import GDN_HEADS, GDN_HEAD_DIM, GDN_KERNEL, LMCache, Zonos3LM, Zonos3LMConfig
    from zonos3.tts.prompt import shear
    from zonos3.tts.superbpe import text_ids as superbpe_text_ids
    from zonos3.tts.superbpe import validate_spec

    t0 = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"[steer-v15] GPU={gpu_name} (sm_{cap[0]}{cap[1]})", flush=True)

    # 1. Load V1.5 checkpoint (v15-model.safetensors + params.json) strictly via Zonos3LM
    ckpt_dir = pathlib.Path(VOL_PATH) / "checkpoints" / "v15"
    st_path = ckpt_dir / "v15-model.safetensors"
    params_path = ckpt_dir / "params.json"
    data_path = pathlib.Path(VOL_PATH) / "processed" / "v15_synth_balanced.pt"
    for req in (st_path, params_path, data_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Modal Vol artifact: {req}")

    params = json.loads(params_path.read_text(encoding="utf-8"))
    cfg = Zonos3LMConfig.from_params(params)
    assert cfg.dim == 1024, f"Expected hidden dim 1024, got {cfg.dim}"
    assert cfg.n_layers > SOURCE_LAYER, f"Model has {cfg.n_layers} layers, need > {SOURCE_LAYER}"
    assert cfg.condition_count == 3, f"Expected 3 condition rows, got {cfg.condition_count}"
    print(
        f"[steer-v15] config: n_layers={cfg.n_layers} dim={cfg.dim} gdn_period={cfg.gdn_period} "
        f"n_codebooks={cfg.n_codebooks} cond_counts={cfg.condition_bucket_counts} target=attn_out_{SOURCE_LAYER} (src={SOURCE_INDEX})",
        flush=True,
    )

    with torch.device("meta"):
        model = Zonos3LM(cfg)
    model.to_empty(device="cpu")
    state = load_file(str(st_path), device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    model.cast(torch.bfloat16)  # weights bf16, balancing_biases kept float32!
    model.to("cuda")
    model.eval()
    for pname, p in model.named_parameters():
        expected_dt = torch.float32 if pname.endswith("balancing_biases") else torch.bfloat16
        assert p.dtype == expected_dt and p.is_cuda, f"Bad param dtype/device: {pname} {p.dtype} {p.device}"
    print(f"[steer-v15] loaded v15-model.safetensors strictly onto cuda (bf16 + f32 balancing_biases) in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. Fetch base Mini SuperBPE tokenizer (for re-tokenizing tag-stripped plain text)
    from zonos3.utils.release import resolve_tokenizer_path

    mini_root = pathlib.Path("/tmp/zonos3_mini_tok")
    snapshot_download(
        repo_id=MINI_REPO,
        allow_patterns=["lm/zonos3_mini/tokenizer/*"],
        local_dir=str(mini_root),
    )
    base_mini_dir = mini_root / "lm" / "zonos3_mini"
    tok_resolved = pathlib.Path(resolve_tokenizer_path(cfg.text_tokenizer_spec["path"], base_mini_dir))
    if not tok_resolved.is_file():
        cands = sorted((base_mini_dir / "tokenizer").glob("*.json"))
        assert cands, f"No tokenizer json under {base_mini_dir / 'tokenizer'}"
        tok_resolved = cands[0]
    print(f"[steer-v15] resolved SuperBPE tokenizer: {tok_resolved.name}", flush=True)
    tok_spec = dict(cfg.text_tokenizer_spec)
    tok_spec["path"] = str(tok_resolved)
    validate_spec(tok_spec, cfg.text_vocab)

    # 3. Load and deduplicate v15_synth_balanced.pt (#dupN removed so each base clip counts once)
    t_load = time.monotonic()
    payload = torch.load(data_path, map_location="cpu", weights_only=False)
    raw_examples = payload["examples"]
    n_raw = len(raw_examples)

    seen_sources: set[str] = set()
    dedup_items: list[dict[str, Any]] = []
    class_raw_counts: Counter[str] = Counter()
    tag_hist: dict[str, Counter[str]] = {
        "expressive.61b_acting": Counter(),
        "delivery.whisper": Counter(),
        "delivery.urgent_shout": Counter(),
        "delivery.irony_warm": Counter(),
        "delivery.paralinguistic": Counter(),
    }
    n_dup_skipped = 0
    n_unused_skipped = 0

    for idx, ex in enumerate(raw_examples):
        src_str = str(ex.get("source", f"idx_{idx}"))
        base_key = src_str.split("#dup", 1)[0]
        if base_key in seen_sources:
            n_dup_skipped += 1
            continue
        seen_sources.add(base_key)

        text = str(ex.get("text") or "").strip()
        dur = float(ex.get("duration") or 0.0)
        codes = ex["codes"]
        if codes.ndim != 2 or codes.shape[1] != cfg.n_codebooks or codes.shape[0] < 6:
            n_unused_skipped += 1
            continue

        plain, classes, acting_tags = _classify_clip(text, dur)
        if not classes:
            n_unused_skipped += 1
            continue

        t_ids = superbpe_text_ids(plain, tok_spec)
        if len(t_ids) < 3:
            n_unused_skipped += 1
            continue
        total_len = cfg.condition_count + len(t_ids) + int(codes.shape[0])
        if total_len > cfg.max_seqlen:
            n_unused_skipped += 1
            continue

        for c_name in classes:
            class_raw_counts[c_name] += 1
            if c_name in tag_hist:
                key = acting_tags[0].lower() if acting_tags else "<untagged_excl!>"
                tag_hist[c_name][key] += 1

        dedup_items.append({
            "source": base_key,
            "speaker": str(ex["speaker"]),
            "plain_text": plain,
            "text_ids": t_ids,
            "codes": codes.to(torch.int32),
            "classes": classes,
            "total_len": total_len,
        })

    del payload, raw_examples
    print(
        f"[steer-v15] deduped {n_raw} -> {len(seen_sources)} unique (skipped {n_dup_skipped} dups, "
        f"{n_unused_skipped} non-target/short) -> {len(dedup_items)} clips for forward pass in {time.monotonic()-t_load:.1f}s",
        flush=True,
    )
    print(f"[steer-v15] candidate class counts: {dict(sorted(class_raw_counts.items()))}", flush=True)

    # Filter to speakers that have >= 2 neutral clips so speaker-centering is well-conditioned
    spk_neu_counts = Counter(it["speaker"] for it in dedup_items if "neutral" in it["classes"])
    valid_speakers = {s for s, n in spk_neu_counts.items() if n >= 2}
    items = [it for it in dedup_items if it["speaker"] in valid_speakers]
    print(
        f"[steer-v15] speakers with >=2 neutral clips: {len(valid_speakers)} / {len({it['speaker'] for it in dedup_items})} "
        f"-> running {len(items)} clips",
        flush=True,
    )

    # Helper to construct exact [L, 11] ids tensor matching Zonos3LM teacher-forcing:
    #   [3 condition rows (all unknown)] + [BOS, *plain_text_ids, EOS] + [sheared 61B codes[:T]]
    unknown_cond_rows = {i: int(cfg.condition_bucket_counts[i]) for i in range(cfg.condition_count)}
    cond_pad_row = [cfg.audio_pad_id] * cfg.n_codebooks + [cfg.text_vocab]

    def build_ids(item: dict[str, Any]) -> tuple[torch.Tensor, int, int]:
        t_ids = item["text_ids"]
        codes = item["codes"]  # [T, 10]
        T = int(codes.shape[0])
        prompt_len = cfg.condition_count + len(t_ids)
        rows = torch.full((prompt_len + T, cfg.n_codebooks + 1), cfg.audio_pad_id, dtype=torch.long)
        rows[:, cfg.n_codebooks] = cfg.text_vocab
        rows[cfg.condition_count : prompt_len, cfg.n_codebooks] = torch.tensor(t_ids, dtype=torch.long)
        sheared = shear(codes, cfg.audio_pad_id)  # [T, 10]
        rows[prompt_len:, : cfg.n_codebooks] = sheared.to(torch.long)
        return rows, prompt_len, T

    # 4. Fast batched forward up to attn_out_9 (early-stopped after L9.attn, vectorized MoE,
    #    FLA chunk_gated_delta_rule with strict oracle parity verification against Zonos3LM.forward!)
    use_fla = False
    fla_fn = None
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        fla_fn = chunk_gated_delta_rule
        use_fla = True
        print("[steer-v15] imported fla.ops.gated_delta_rule.chunk_gated_delta_rule", flush=True)
    except Exception as exc:
        print(f"[steer-v15] FLA unavailable ({exc}); using batched float32 GDN recurrence", flush=True)

    def _batched_rope(x: torch.Tensor, theta: float) -> torch.Tensor:
        # x: [B, L, H, hd]
        B, L, H, hd = x.shape
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        freqs = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
        angles = pos[:, None] * freqs[None, :]  # [L, hd//2]
        cos = angles.cos()[None, :, None, :]
        sin = angles.sin()[None, :, None, :]
        pairs = x.float().reshape(B, L, H, hd // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)

    @torch.no_grad()
    def forward_attn_out_9_batched(ids_batch: torch.Tensor, allow_fla: bool) -> torch.Tensor:
        """Return attn_out_9 [B, L, 1024] in float32, mathematically matching Zonos3LM.forward."""
        B, L, _ = ids_batch.shape
        embedders = model.multi_embedder.embedders
        x = sum(F.embedding(ids_batch[:, :, cb], embedders[cb].weight) for cb in range(cfg.n_codebooks + 1))
        for table in range(cfg.condition_count):
            x[:, table, :] = model.condition_embeddings[table].weight[cfg.condition_bucket_counts[table]]
        x = F.rms_norm(x, (cfg.dim,), eps=cfg.norm_eps)

        sources = [x]
        queries = model.block_attnres_queries

        def route(srcs: list[torch.Tensor], q_vec: torch.Tensor) -> torch.Tensor:
            bank = torch.stack(srcs, dim=0)  # [S, B, L, D]
            keys = F.rms_norm(bank, (cfg.dim,), eps=cfg.norm_eps)
            scores = (keys * q_vec.view(1, 1, 1, cfg.dim)).sum(-1, dtype=torch.float32)
            weights = scores.softmax(0).to(bank.dtype)
            return (bank * weights.unsqueeze(-1)).sum(0)

        for layer in range(SOURCE_LAYER + 1):
            block = model.layers[layer]
            mixed = route(sources, queries[2 * layer])
            attn_in = F.rms_norm(mixed, (cfg.dim,), weight=block.attention_norm.weight, eps=cfg.norm_eps)

            if cfg.uses_gdn(layer):
                a = block.attention
                heads, hd, kernel = GDN_HEADS, GDN_HEAD_DIM, GDN_KERNEL
                inner = heads * hd
                proj = F.linear(attn_in, a.in_proj.weight)
                qkv, z, aa, b = proj.split((3 * inner, inner, heads, heads), -1)
                seq = F.pad(qkv.transpose(1, 2), (kernel - 1, 0))
                conv = F.silu(F.conv1d(seq, a.conv.weight, groups=3 * inner)).transpose(1, 2)
                q, k, v = [part.reshape(B, L, heads, hd).float() for part in conv.split(inner, -1)]
                q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
                k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
                g_log = -a.A_log.float().exp().view(1, 1, heads) * F.softplus(aa.float() + a.dt_bias.float().view(1, 1, heads))
                beta = b.float().sigmoid()

                if allow_fla and fla_fn is not None:
                    rec, _ = fla_fn(
                        q.to(attn_in.dtype),
                        k.to(attn_in.dtype),
                        v.to(attn_in.dtype),
                        g=g_log,
                        beta=beta.to(attn_in.dtype),
                        scale=hd**-0.5,
                        use_qk_l2norm_in_kernel=False,
                    )
                    recurrent = rec.to(attn_in.dtype)
                else:
                    decay = torch.exp(g_log)
                    state = torch.zeros(B, heads, hd, hd, dtype=torch.float32, device=attn_in.device)
                    outs = []
                    scale = hd**-0.5
                    for t_step in range(L):
                        state = state * decay[:, t_step, :, None, None]
                        kt = k[:, t_step]  # [B, H, hd]
                        pred = (state * kt[:, :, None, :]).sum(-1)
                        delta = beta[:, t_step, :, None] * (v[:, t_step] - pred)
                        state = state + delta[:, :, :, None] * kt[:, :, None, :]
                        outs.append((state * (q[:, t_step] * scale)[:, :, None, :]).sum(-1))
                    recurrent = torch.stack(outs, dim=1).to(attn_in.dtype)

                normalized = F.rms_norm(recurrent, (hd,), weight=a.out_weight, eps=1e-5)
                gated = (normalized.float() * F.silu(z.reshape(B, L, heads, hd).float())).to(attn_in.dtype).reshape(B, L, inner)
                attention = F.linear(gated, a.wo.weight)
            else:
                a = block.attention
                nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
                gate = F.linear(attn_in, a.gater.weight).sigmoid()
                q = F.linear(attn_in, a.wq.weight).view(B, L, nh, hd)
                kv = F.linear(attn_in, a.wkv.weight.reshape(2 * nkv * hd, cfg.dim))
                k = kv[..., : nkv * hd].view(B, L, nkv, hd)
                v = kv[..., nkv * hd :].view(B, L, nkv, hd)
                q = F.rms_norm(q, (hd,), eps=1e-6) * a.temp.abs().view(1, 1, nh, 1)
                k = F.rms_norm(k, (hd,), eps=1e-6)
                q = _batched_rope(q, cfg.rope_theta)
                k = _batched_rope(k, cfg.rope_theta)
                rep = nh // nkv
                key = k.to(q.dtype).repeat_interleave(rep, dim=2).transpose(1, 2)
                val = v.to(q.dtype).repeat_interleave(rep, dim=2).transpose(1, 2)
                sdpa = F.scaled_dot_product_attention(q.transpose(1, 2), key, val, is_causal=True, scale=hd**-0.5).transpose(1, 2)
                attention = F.linear((sdpa * gate.unsqueeze(-1)).reshape(B, L, nh * hd), a.wo.weight)

            if layer == SOURCE_LAYER:
                return attention.float()

            sources.append(attention)
            mixed = route(sources, queries[2 * layer + 1])
            ffn_in = F.rms_norm(mixed, (cfg.dim,), weight=block.ffn_norm.weight, eps=cfg.norm_eps)
            f = block.feed_forward
            x2d = ffn_in.reshape(B * L, cfg.dim)
            if layer == 0:
                hidden = cfg.ffn_hidden
                flat = F.linear(x2d, f.w_in.weight.reshape(2 * hidden, -1))
                ffn_out = F.linear(flat[:, :hidden] * F.silu(flat[:, hidden:]), f.w_out.weight).view(B, L, cfg.dim)
            else:
                r_in = F.rms_norm(x2d, (cfg.dim,), weight=f.router.rmsnorm_eda.weight, eps=cfg.norm_eps)
                r_logits = F.linear(r_in, f.router.router_linear.weight)
                bias = f.router.balancing_biases.float()
                choices = torch.topk(r_logits.float() - bias, cfg.moe_topk, dim=-1).indices
                weights = r_logits.float().gather(-1, choices).softmax(-1)
                latent = F.linear(x2d, f.latent_down.weight)
                gate_up_proj, w2 = f.experts.gate_up_proj, f.experts.down_proj
                half = gate_up_proj.shape[1] // 2
                N = B * L
                flat_exp = choices.reshape(-1)
                flat_w = weights.reshape(-1)
                flat_tok = torch.arange(N, device=x2d.device).repeat_interleave(cfg.moe_topk)
                order = torch.argsort(flat_exp)
                s_exp, s_tok, s_w = flat_exp[order], flat_tok[order], flat_w[order]
                uniq_e, cnts = torch.unique_consecutive(s_exp, return_counts=True)
                out_lat = torch.zeros_like(latent)
                off = 0
                for e_id, cnt in zip(uniq_e.tolist(), cnts.tolist()):
                    t_idx = s_tok[off : off + cnt]
                    w_e = s_w[off : off + cnt]
                    gu = F.linear(latent[t_idx], gate_up_proj[e_id])
                    h_e = F.silu(gu[:, :half]) * gu[:, half:]
                    eo = F.linear(h_e, w2[e_id])
                    out_lat.index_add_(0, t_idx, (eo.float() * w_e.unsqueeze(-1)).to(latent.dtype))
                    off += cnt
                ffn_out = F.linear(out_lat, f.latent_up.weight).view(B, L, cfg.dim)
            sources.append(ffn_out)

        raise RuntimeError("Unreachable")

    # 5. Strict numerical parity verification vs unmodified Zonos3LM.forward(..., capture=cap)["attn_out_9"]
    probe_items = items[:5]
    oracle_pooled: list[np.ndarray] = []
    probe_built = [build_ids(it) for it in probe_items]
    for rows, p_len, T in probe_built:
        cap_dict: dict[str, np.ndarray] = {}
        model.forward(rows, LMCache(), speaker_rows=None, condition_rows=unknown_cond_rows, capture=cap_dict)
        a9 = cap_dict[f"attn_out_{SOURCE_LAYER}"]
        oracle_pooled.append(a9[p_len : p_len + T].mean(axis=0))

    max_l = max(r.shape[0] for r, _, _ in probe_built)
    pad_batch = torch.full((len(probe_built), max_l, cfg.n_codebooks + 1), cfg.audio_pad_id, dtype=torch.long, device="cuda")
    pad_batch[:, :, cfg.n_codebooks] = cfg.text_vocab
    for bi, (rows, _, _) in enumerate(probe_built):
        pad_batch[bi, : rows.shape[0]] = rows.to("cuda")

    def _check_parity(allow_fla: bool) -> tuple[bool, float, float]:
        try:
            fast_a9 = forward_attn_out_9_batched(pad_batch, allow_fla=allow_fla).cpu().numpy()
        except Exception as exc:
            print(f"[steer-v15] parity check (allow_fla={allow_fla}) raised: {exc}", flush=True)
            return False, float("inf"), 0.0
        max_diff = 0.0
        min_cos = 1.0
        for bi, (_, p_len, T) in enumerate(probe_built):
            got = fast_a9[bi, p_len : p_len + T].mean(axis=0)
            ref = oracle_pooled[bi]
            diff = float(np.max(np.abs(got - ref)))
            cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
            max_diff = max(max_diff, diff)
            min_cos = min(min_cos, cos)
        ok = (max_diff < 5e-3) and (min_cos > 0.9995)
        print(f"[steer-v15] parity(allow_fla={allow_fla}): max_abs_diff={max_diff:.6f} min_cos={min_cos:.6f} ok={ok}", flush=True)
        return ok, max_diff, min_cos

    parity_ok, parity_max_diff, parity_min_cos = (False, float("inf"), 0.0)
    if use_fla:
        parity_ok, parity_max_diff, parity_min_cos = _check_parity(True)
        if not parity_ok:
            use_fla = False
    if not parity_ok:
        parity_ok, parity_max_diff, parity_min_cos = _check_parity(False)
        if not parity_ok:
            raise RuntimeError(f"Batched parity check failed even without FLA! diff={parity_max_diff} cos={parity_min_cos}")

    # 6. Run length-bucketed batched teacher-forced extraction over all valid clips
    items.sort(key=lambda x: x["total_len"])
    BATCH_SIZE = 32
    t_ext = time.monotonic()

    # Accumulate per-speaker sums per class: spk_sums[cls][spk] = [sum_vec_f64, count]
    ALL_CLASSES = (
        "neutral",
        "expressive.61b_acting",
        "delivery.whisper",
        "delivery.urgent_shout",
        "delivery.irony_warm",
        "delivery.paralinguistic",
    )
    spk_sums: dict[str, dict[str, list[Any]]] = {c: {} for c in ALL_CLASSES}
    neu_norms: list[float] = []

    n_items = len(items)
    for start in range(0, n_items, BATCH_SIZE):
        batch = items[start : start + BATCH_SIZE]
        built = [build_ids(it) for it in batch]
        max_l = max(r.shape[0] for r, _, _ in built)
        B = len(batch)
        ids_b = torch.full((B, max_l, cfg.n_codebooks + 1), cfg.audio_pad_id, dtype=torch.long, device="cuda")
        ids_b[:, :, cfg.n_codebooks] = cfg.text_vocab
        for bi, (rows, _, _) in enumerate(built):
            ids_b[bi, : rows.shape[0]] = rows.to("cuda")

        a9_b = forward_attn_out_9_batched(ids_b, allow_fla=use_fla)  # [B, max_l, 1024] f32
        pooled = torch.empty((B, cfg.dim), dtype=torch.float64)
        for bi, (_, p_len, T) in enumerate(built):
            pooled[bi] = a9_b[bi, p_len : p_len + T].mean(dim=0).double().cpu()
        pooled_np = pooled.numpy()

        for bi, it in enumerate(batch):
            vec = pooled_np[bi]
            spk = it["speaker"]
            if "neutral" in it["classes"]:
                neu_norms.append(float(np.linalg.norm(vec)))
            for c_name in it["classes"]:
                slot = spk_sums[c_name].get(spk)
                if slot is None:
                    spk_sums[c_name][spk] = [vec.copy(), 1]
                else:
                    slot[0] += vec
                    slot[1] += 1

        done = min(start + BATCH_SIZE, n_items)
        if done == n_items or (start // BATCH_SIZE) % 50 == 0:
            el = max(1e-6, time.monotonic() - t_ext)
            print(f"[steer-v15] extracted {done}/{n_items} clips ({done/el:.1f} clips/s)", flush=True)

    extract_elapsed = time.monotonic() - t_ext
    neu_mean_norm = float(np.mean(neu_norms)) if neu_norms else 0.0
    print(f"[steer-v15] extraction complete in {extract_elapsed:.1f}s | neutral attn_out_9 mean L2 norm={neu_mean_norm:.5f}", flush=True)

    # 7. Compute speaker-centered mean-difference vectors for all 5 61B Acting directions
    #    Vectors are stored as raw speaker-centered mean-difference vectors (matching Zyphra directions.py:13).
    DIRECTIONS = [
        ("expressive.61b_acting", "expressive", "61b_acting"),
        ("delivery.whisper", "delivery", "whisper"),
        ("delivery.urgent_shout", "delivery", "urgent_shout"),
        ("delivery.irony_warm", "delivery", "irony_warm"),
        ("delivery.paralinguistic", "delivery", "paralinguistic"),
    ]
    neu_means = {spk: s_vec / cnt for spk, (s_vec, cnt) in spk_sums["neutral"].items() if cnt >= 2}

    vectors: dict[str, np.ndarray] = {}
    dir_stats: dict[str, dict[str, Any]] = {}
    voiceai_projections: dict[str, dict[str, float]] = {}

    rng = random.Random(SEED)
    for did, _set_name, _name in DIRECTIONS:
        pos_map = spk_sums[did]
        shared_spks = sorted(s for s in pos_map.keys() if s in neu_means)
        if len(shared_spks) < 5:
            raise RuntimeError(f"Direction {did} only matched {len(shared_spks)} shared speakers!")

        # Equal-speaker-weighted speaker-centered mean-difference (prevents 6 VoiceAI speakers drowning out 250+ synth)
        deltas_per_spk = [pos_map[s][0] / pos_map[s][1] - neu_means[s] for s in shared_spks]
        mean_diff = np.mean(np.stack(deltas_per_spk, axis=0), axis=0).astype(np.float64)

        # Clip-weighted speaker-centered comparison (diagnostic only)
        clip_num = np.zeros(cfg.dim, dtype=np.float64)
        clip_den = 0
        for s in shared_spks:
            s_sum, s_cnt = pos_map[s]
            clip_num += s_sum - s_cnt * neu_means[s]
            clip_den += s_cnt
        clip_mean_diff = clip_num / max(1, clip_den)
        cos_spk_vs_clip = float(
            np.dot(mean_diff, clip_mean_diff) / (np.linalg.norm(mean_diff) * np.linalg.norm(clip_mean_diff) + 1e-12)
        )

        # 50/50 split-half speaker reliability diagnostic
        shuf = list(shared_spks)
        rng.shuffle(shuf)
        mid = len(shuf) // 2
        h1 = np.mean([pos_map[s][0] / pos_map[s][1] - neu_means[s] for s in shuf[:mid]], axis=0)
        h2 = np.mean([pos_map[s][0] / pos_map[s][1] - neu_means[s] for s in shuf[mid:]], axis=0)
        split_half_cos = float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-12))

        vec_f32 = np.ascontiguousarray(mean_diff, dtype=np.float32)
        norm = float(np.linalg.norm(vec_f32))
        rms = float(np.sqrt(np.mean(np.square(vec_f32, dtype=np.float64))))
        if not (np.all(np.isfinite(vec_f32)) and norm > 1e-5):
            raise RuntimeError(f"Degenerate direction vector {did}: norm={norm}")

        # Measure per-VoiceAI speaker empirical projection onto this direction
        denom_sq = float(np.dot(mean_diff, mean_diff)) + 1e-12
        vai_proj: dict[str, float] = {}
        for s in sorted(VOICEAI_DELIVERY_CALIBRATION["by_speaker"].keys()):
            if s in pos_map and s in neu_means:
                d_s = pos_map[s][0] / pos_map[s][1] - neu_means[s]
                vai_proj[s] = round(float(np.dot(d_s, mean_diff) / denom_sq), 4)
        voiceai_projections[did] = vai_proj

        vectors[did] = vec_f32
        dir_stats[did] = {
            "n_clips": int(clip_den),
            "n_speakers": int(len(shared_spks)),
            "n_neutral_clips_total": int(sum(spk_sums["neutral"][s][1] for s in shared_spks)),
            "l2_norm": round(norm, 6),
            "rms": round(rms, 6),
            "relative_shift_pct_of_attn_out_9": round(100.0 * norm / max(1e-9, neu_mean_norm), 3),
            "speaker_vs_clip_weighted_cos": round(cos_spk_vs_clip, 5),
            "split_half_speaker_cos": round(split_half_cos, 5),
            "top_matched_cues": dict(tag_hist[did].most_common(12)),
        }
        print(
            f"[steer-v15] {did}: clips={clip_den} spks={len(shared_spks)} "
            f"l2={norm:.6f} rms={rms:.6f} split_half_cos={split_half_cos:.4f} spk_vs_clip={cos_spk_vs_clip:.4f}",
            flush=True,
        )

    # Pairwise cosine similarity matrix across all 5 directions
    # Orthogonalize expressive.61b_acting against delivery.whisper (matching Zyphra's
    # emotion_directions_mect60k_axes_x10 common-mode whisper removal) so the 6x larger
    # unvoiced whisper shift never bleeds whisper into voiced expressive lines.
    raw_act = vectors["expressive.61b_acting"].astype(np.float64)
    wh_vec = vectors["delivery.whisper"].astype(np.float64)
    wh_unit = wh_vec / (float(np.linalg.norm(wh_vec)) + 1e-12)
    raw_act_wh_cos = float(np.dot(raw_act, wh_unit) / (float(np.linalg.norm(raw_act)) + 1e-12))
    orth_act = raw_act - float(np.dot(raw_act, wh_unit)) * wh_unit
    orth_act_f32 = np.ascontiguousarray(orth_act, dtype=np.float32)
    orth_norm = float(np.linalg.norm(orth_act_f32))
    orth_kept_ratio = orth_norm / max(1e-12, float(np.linalg.norm(raw_act)))
    # Also compute split-half reliability of the orthogonalized expressive.61b_acting vector
    act_spks = sorted(s for s in spk_sums["expressive.61b_acting"].keys() if s in neu_means)
    rng_orth = random.Random(SEED + 1)
    rng_orth.shuffle(act_spks)
    mid_a = len(act_spks) // 2
    ha1 = np.mean([spk_sums["expressive.61b_acting"][s][0] / spk_sums["expressive.61b_acting"][s][1] - neu_means[s] for s in act_spks[:mid_a]], axis=0)
    ha2 = np.mean([spk_sums["expressive.61b_acting"][s][0] / spk_sums["expressive.61b_acting"][s][1] - neu_means[s] for s in act_spks[mid_a:]], axis=0)
    ha1 = ha1 - float(np.dot(ha1, wh_unit)) * wh_unit
    ha2 = ha2 - float(np.dot(ha2, wh_unit)) * wh_unit
    orth_split_cos = float(np.dot(ha1, ha2) / (np.linalg.norm(ha1) * np.linalg.norm(ha2) + 1e-12))
    vectors["expressive.61b_acting"] = orth_act_f32
    dir_stats["expressive.61b_acting"].update({
        "raw_l2_norm_before_whisper_orth": dir_stats["expressive.61b_acting"]["l2_norm"],
        "raw_cos_with_whisper_before_orth": round(raw_act_wh_cos, 5),
        "orthogonalized_against": "delivery.whisper",
        "norm_kept_after_orthogonalisation": round(orth_kept_ratio, 5),
        "l2_norm": round(orth_norm, 6),
        "rms": round(float(np.sqrt(np.mean(np.square(orth_act_f32, dtype=np.float64)))), 6),
        "relative_shift_pct_of_attn_out_9": round(100.0 * orth_norm / max(1e-9, neu_mean_norm), 3),
        "split_half_speaker_cos_orthogonalized": round(orth_split_cos, 5),
    })
    print(
        f"[steer-v15] expressive.61b_acting orthogonalized vs delivery.whisper: "
        f"raw_cos={raw_act_wh_cos:.4f} -> 0.0000 | l2={orth_norm:.6f} (kept={orth_kept_ratio:.3f}) | "
        f"orth_split_half_cos={orth_split_cos:.4f}",
        flush=True,
    )

    dir_ids = [d[0] for d in DIRECTIONS]
    cos_matrix: dict[str, dict[str, float]] = {}
    for d1 in dir_ids:
        v1 = vectors[d1].astype(np.float64)
        n1 = float(np.linalg.norm(v1)) + 1e-12
        cos_matrix[d1] = {}
        for d2 in dir_ids:
            v2 = vectors[d2].astype(np.float64)
            n2 = float(np.linalg.norm(v2)) + 1e-12
            cos_matrix[d1][d2] = round(float(np.dot(v1, v2) / (n1 * n2)), 5)

    # 8. Write bundle.json + 2 set directories (manifest.json + .npy + calibration.json) and compile steer_v15.gguf
    stage = pathlib.Path("/tmp/steer_v15_bundle")
    if stage.exists():
        import shutil
        shutil.rmtree(stage)
    exp_dir = stage / "v15_expressive"
    del_dir = stage / "v15_delivery"
    exp_dir.mkdir(parents=True, exist_ok=True)
    del_dir.mkdir(parents=True, exist_ok=True)

    np.save(exp_dir / "61b_acting.npy", vectors["expressive.61b_acting"])
    (exp_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dim": 1024,
                "space": "attnres_source",
                "source_index": SOURCE_INDEX,
                "source_name": f"L{SOURCE_LAYER}.attn",
                "prompt_conditioning": "speaker_row=no,condition_rows=3:unknown",
                "center": "speaker",
                "checkpoint": "/vol/checkpoints/v15/v15-model.safetensors",
                "directions": {
                    "61b_acting": {
                        "file": "61b_acting.npy",
                        "kind": "named",
                        "norm": float(np.linalg.norm(vectors["expressive.61b_acting"])),
                    }
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (exp_dir / "calibration.json").write_text(json.dumps(VOICEAI_EXPRESSIVE_CALIBRATION, indent=2) + "\n", encoding="utf-8")

    del_manifest_dirs: dict[str, Any] = {}
    for short in ("whisper", "urgent_shout", "irony_warm", "paralinguistic"):
        did = f"delivery.{short}"
        np.save(del_dir / f"{short}.npy", vectors[did])
        del_manifest_dirs[short] = {
            "file": f"{short}.npy",
            "kind": "named",
            "norm": float(np.linalg.norm(vectors[did])),
        }
    (del_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dim": 1024,
                "space": "attnres_source",
                "source_index": SOURCE_INDEX,
                "source_name": f"L{SOURCE_LAYER}.attn",
                "prompt_conditioning": "speaker_row=no,condition_rows=3:unknown",
                "center": "speaker",
                "checkpoint": "/vol/checkpoints/v15/v15-model.safetensors",
                "directions": del_manifest_dirs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (del_dir / "calibration.json").write_text(json.dumps(VOICEAI_DELIVERY_CALIBRATION, indent=2) + "\n", encoding="utf-8")

    bundle_spec = {
        "name": "v15_61b_acting_pack",
        "sets": {
            "expressive": "v15_expressive",
            "delivery": "v15_delivery",
        },
        "timing": {
            "delivery.whisper": [[0.0, 1.0], [1.0, 1.076], [2.0, 1.121], [4.0, 1.104]],
        },
        "steer_release": {
            "onset_seconds": 3.5,
            "ramp_seconds": 1.0,
            "hold": 0.4,
            "exempt": ["delivery.whisper"],
        },
        "ui": {
            "groups": [
                {"id": "expressive", "label": "61B Acting", "hue": "c6"},
                {"id": "delivery", "label": "Delivery", "hue": "c5"},
            ],
            "controls": [
                {
                    "id": "61b_acting",
                    "label": "61B Acting",
                    "type": "unipolar",
                    "group": "expressive",
                    "map": {"+": {"expressive.61b_acting": 1}},
                    "range": [0, 3],
                    "safe": [0, 1.5],
                    "collapse": None,
                    "spannable": True,
                    "identity": None,
                    "effect": "General 61B expressive acting shift extracted from V1.5 L9.attn.",
                },
                {
                    "id": "whisper",
                    "label": "Whisper",
                    "type": "unipolar",
                    "group": "delivery",
                    "map": {"+": {"delivery.whisper": 1}},
                    "range": [0, 3],
                    "safe": [0, 1.8],
                    "collapse": None,
                    "spannable": True,
                    "identity": None,
                    "effect": "Unvoiced breathy whisper delivery.",
                },
                {
                    "id": "urgent_shout",
                    "label": "Urgent / Shout",
                    "type": "unipolar",
                    "group": "delivery",
                    "map": {"+": {"delivery.urgent_shout": 1}},
                    "range": [0, 3],
                    "safe": [0, 1.6],
                    "collapse": None,
                    "spannable": True,
                    "identity": None,
                    "effect": "High-arousal urgent projection and exclamation delivery.",
                },
                {
                    "id": "irony_warm",
                    "label": "Irony / Warm",
                    "type": "unipolar",
                    "group": "delivery",
                    "map": {"+": {"delivery.irony_warm": 1}},
                    "range": [0, 3],
                    "safe": [0, 1.6],
                    "collapse": None,
                    "spannable": True,
                    "identity": None,
                    "effect": "Dry understatement, conversational irony, and warm composed delivery.",
                },
                {
                    "id": "paralinguistic",
                    "label": "Paralinguistic",
                    "type": "unipolar",
                    "group": "delivery",
                    "map": {"+": {"delivery.paralinguistic": 1}},
                    "range": [0, 3],
                    "safe": [0, 1.5],
                    "collapse": None,
                    "spannable": True,
                    "identity": None,
                    "effect": "Non-verbal acting cues (sigh, laugh, chuckle, gasp); pairs with steer_release.",
                },
            ],
            "accents": [],
            "presets": {},
            "preview_text": "Wait a second, I think the hallway mic is still on.",
            "request_defaults": {"speaker_mode": "embedding"},
            "identity_threshold": 0.8,
        },
    }
    bundle_json = stage / "bundle.json"
    bundle_json.write_text(json.dumps(bundle_spec, indent=2) + "\n", encoding="utf-8")

    # Validate via zonos3.tts.steering.load_bundle BEFORE packing GGUF
    from zonos3.tts.steering import controls_document, load_bundle

    loaded_bundle = load_bundle(bundle_json)
    ctrl_doc = controls_document(loaded_bundle, speaker_embedding_dim=cfg.speaker_embedding_dim)
    assert sorted(loaded_bundle.directions.keys()) == sorted(dir_ids), f"Bundle mismatch: {loaded_bundle.directions.keys()}"
    assert loaded_bundle.hidden_sources == [SOURCE_INDEX], f"Unexpected hidden_sources: {loaded_bundle.hidden_sources}"

    out_gguf = ckpt_dir / "steer_v15.gguf"
    cmd = [
        sys.executable,
        "/opt/ZONOS3-Mini/tools/convert_gguf.py",
        "steer",
        str(bundle_json),
        "-o",
        str(out_gguf),
    ]
    print(f"[steer-v15] running: {' '.join(cmd)}", flush=True)
    conv_env = {**os.environ, "PYTHONPATH": "/opt/ZONOS3-Mini/model/src" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    proc = subprocess.run(cmd, env=conv_env, capture_output=True, text=True, check=True)
    print(proc.stdout, flush=True)
    if proc.stderr.strip():
        print(proc.stderr, flush=True)

    gguf_sha = _sha256(out_gguf)
    gguf_bytes = out_gguf.stat().st_size

    # Verify compiled GGUF tensors with gguf.GGUFReader
    import gguf as gguf_mod

    reader = gguf_mod.GGUFReader(str(out_gguf))
    gguf_ids = list(reader.fields["zonos3_steer.direction.ids"].contents())
    gguf_sources = list(reader.fields["zonos3_steer.set.sources"].contents())
    gguf_hidden_size = int(reader.fields["zonos3_steer.hidden_size"].contents())
    assert gguf_ids == dir_ids, f"GGUF direction order mismatch: {gguf_ids} != {dir_ids}"
    assert gguf_sources == [SOURCE_INDEX, SOURCE_INDEX], f"GGUF sources mismatch: {gguf_sources}"
    assert gguf_hidden_size == 1024, f"GGUF hidden_size mismatch: {gguf_hidden_size}"
    assert len(reader.tensors) == 5, f"Expected 5 tensors, got {len(reader.tensors)}"
    for ti, t in enumerate(reader.tensors):
        arr = np.asarray(t.data, dtype=np.float32)
        assert arr.shape == (1024,) and np.allclose(arr, vectors[dir_ids[ti]], atol=1e-7)

    total_elapsed = time.monotonic() - t0
    est_usd = (total_elapsed / 3600.0) * L4_HOURLY_USD

    report = {
        "schema": "voiceai.steer_v15_report/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": f"{gpu_name} (sm_{cap[0]}{cap[1]})",
        "use_fla_gdn": use_fla,
        "oracle_parity": {
            "n_probe_clips": len(probe_items),
            "max_abs_diff": round(parity_max_diff, 6),
            "min_cosine_sim": round(parity_min_cos, 6),
            "passed": parity_ok,
        },
        "source_checkpoint": "/vol/checkpoints/v15/v15-model.safetensors",
        "source_dataset": "/vol/processed/v15_synth_balanced.pt",
        "prompt_conditioning": "speaker_row=no,condition_rows=3:unknown",
        "tags_stripped_from_text": True,
        "center": "speaker",
        "space": "attnres_source",
        "source_index": SOURCE_INDEX,
        "source_name": f"L{SOURCE_LAYER}.attn",
        "dim": 1024,
        "dataset_summary": {
            "raw_examples": n_raw,
            "deduped_unique_examples": len(seen_sources),
            "duplicates_removed": n_dup_skipped,
            "clips_extracted": n_items,
            "qualifying_speakers_ge2_neutral": len(valid_speakers),
            "neutral_attn_out_9_mean_l2_norm": round(neu_mean_norm, 6),
            "candidate_class_counts": dict(sorted(class_raw_counts.items())),
        },
        "directions": dir_stats,
        "pairwise_cosine_matrix": cos_matrix,
        "voiceai_empirical_projections": voiceai_projections,
        "steer_release": bundle_spec["steer_release"],
        "calibrations": {
            "expressive": VOICEAI_EXPRESSIVE_CALIBRATION,
            "delivery": VOICEAI_DELIVERY_CALIBRATION,
        },
        "controls_document_keys": sorted(ctrl_doc["directions"].keys()),
        "gguf": {
            "volume_path": "/vol/checkpoints/v15/steer_v15.gguf",
            "bytes": gguf_bytes,
            "sha256": gguf_sha,
            "direction_ids": gguf_ids,
            "set_sources": gguf_sources,
            "hidden_size": gguf_hidden_size,
            "n_tensors": len(reader.tensors),
        },
        "timing_s": {
            "extraction_s": round(extract_elapsed, 2),
            "total_s": round(total_elapsed, 2),
        },
        "est_modal_l4_usd": round(est_usd, 4),
    }

    report_vol_path = ckpt_dir / "steer_v15_report.json"
    report_vol_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(
        f"[steer-v15] DONE: {out_gguf} ({gguf_bytes} B, sha256={gguf_sha[:16]}...) "
        f"total={total_elapsed:.1f}s est_usd=${est_usd:.4f}",
        flush=True,
    )
    return report


@app.local_entrypoint()
def main(out_report: str = "benchmarks/results/steer_v15_report.json") -> None:
    report = extract_steer_v15.remote()
    out_p = pathlib.Path(out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out_p} (gguf sha256={report['gguf']['sha256']})")
