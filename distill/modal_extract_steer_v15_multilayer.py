"""Modal L4 Multi-Layer Student Steering Extractor (`L7.attn`, `L8.attn`, `L9.attn`, `L10.attn`).

Derived from `distill/modal_extract_steer_v15.py` (original left untouched).
Single batched forward pass over deduplicated `/vol/processed/v15_synth_balanced.pt` using
`/vol/checkpoints/v15/v15-model.safetensors`, capturing `attn_out_{7,8,9,10}` (`source_index`
`15, 17, 19, 21`) with inline `[tag]` markers stripped from text.

Outputs on Modal Volume `/vol/checkpoints/v15/multilayer/`:
  - `steer_v15_L7.gguf`  (source_index=15, L7.attn — last global attention layer)
  - `steer_v15_L8.gguf`  (source_index=17, L8.attn — preceding GDN neighbor)
  - `steer_v15_L10.gguf` (source_index=21, L10.attn — following GDN neighbor; verified active in zonos3-graph.cpp:658-688)
  - `steer_v15_multilayer_report.json`

Usage:
    uvx --from modal modal run distill/modal_extract_steer_v15_multilayer.py
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-steer-v15-multilayer"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
MINI_REPO = "Zyphra/ZONOS3-Mini"
L4_HOURLY_USD = 0.80
TARGET_LAYERS = (7, 8, 9, 10)  # source_index = 15, 17, 19, 21
MAX_LAYER = max(TARGET_LAYERS)
SEED = 20261227

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Exact same image recipe as distill/modal_extract_steer_v15.py for instant cache hit.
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


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_tags(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _classify_clip(text: str, duration_s: float) -> tuple[str, set[str], list[str]]:
    raw_tags = _TAG_RE.findall(text)
    acting_tags = [t.strip() for t in raw_tags if not _PAUSE_TAG_RE.match(t.strip())]
    plain = _strip_tags(text)
    words = plain.split()
    classes: set[str] = set()

    if not plain or duration_s < 0.35:
        return plain, classes, acting_tags

    if not raw_tags:
        has_excl = "!" in plain
        digit_cnt = len(re.findall(r"\d", plain))
        if has_excl and len(words) >= 4:
            classes.add("delivery.urgent_shout")
        elif len(words) >= 5 and duration_s >= 1.5 and digit_cnt < 2 and not has_excl:
            classes.add("neutral")
        return plain, classes, acting_tags

    if not acting_tags:
        return plain, classes, acting_tags

    classes.add("expressive.61b_acting")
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
def extract_multilayer() -> dict[str, Any]:
    import gguf as gguf_mod
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from zonos3.reference.lm import GDN_HEADS, GDN_HEAD_DIM, GDN_KERNEL, LMCache, Zonos3LM, Zonos3LMConfig
    from zonos3.tts.prompt import shear
    from zonos3.tts.steering import load_bundle
    from zonos3.tts.superbpe import text_ids as superbpe_text_ids
    from zonos3.tts.superbpe import validate_spec
    from zonos3.utils.release import resolve_tokenizer_path

    t0 = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"[steer-ml] GPU={gpu_name} (sm_{cap[0]}{cap[1]}) layers={TARGET_LAYERS}", flush=True)

    ckpt_dir = pathlib.Path(VOL_PATH) / "checkpoints" / "v15"
    st_path = ckpt_dir / "v15-model.safetensors"
    params_path = ckpt_dir / "params.json"
    data_path = pathlib.Path(VOL_PATH) / "processed" / "v15_synth_balanced.pt"
    ref_l9_gguf = ckpt_dir / "steer_v15.gguf"
    for req in (st_path, params_path, data_path, ref_l9_gguf):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Modal Vol artifact: {req}")

    params = json.loads(params_path.read_text(encoding="utf-8"))
    cfg = Zonos3LMConfig.from_params(params)
    assert cfg.dim == 1024 and cfg.n_layers > MAX_LAYER and cfg.condition_count == 3

    with torch.device("meta"):
        model = Zonos3LM(cfg)
    model.to_empty(device="cpu")
    state = load_file(str(st_path), device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    model.cast(torch.bfloat16)
    model.to("cuda")
    model.eval()
    print(f"[steer-ml] loaded checkpoint in {time.monotonic()-t0:.1f}s", flush=True)

    # Read reference L9 delivery.whisper vector for cross-check
    ref_reader = gguf_mod.GGUFReader(str(ref_l9_gguf))
    ref_ids = list(ref_reader.fields["zonos3_steer.direction.ids"].contents())
    ref_wh_idx = ref_ids.index("delivery.whisper")
    ref_l9_whisper = np.asarray(ref_reader.tensors[ref_wh_idx].data, dtype=np.float32).copy()

    # Fetch SuperBPE tokenizer
    mini_root = pathlib.Path("/tmp/zonos3_mini_tok")
    snapshot_download(repo_id=MINI_REPO, allow_patterns=["lm/zonos3_mini/tokenizer/*"], local_dir=str(mini_root))
    base_mini_dir = mini_root / "lm" / "zonos3_mini"
    tok_resolved = pathlib.Path(resolve_tokenizer_path(cfg.text_tokenizer_spec["path"], base_mini_dir))
    if not tok_resolved.is_file():
        cands = sorted((base_mini_dir / "tokenizer").glob("*.json"))
        tok_resolved = cands[0]
    tok_spec = dict(cfg.text_tokenizer_spec)
    tok_spec["path"] = str(tok_resolved)
    validate_spec(tok_spec, cfg.text_vocab)

    # Load & deduplicate dataset identically to modal_extract_steer_v15.py
    payload = torch.load(data_path, map_location="cpu", weights_only=False)
    raw_examples = payload["examples"]
    n_raw = len(raw_examples)
    seen_sources: set[str] = set()
    dedup_items: list[dict[str, Any]] = []
    for idx, ex in enumerate(raw_examples):
        src_str = str(ex.get("source", f"idx_{idx}"))
        base_key = src_str.split("#dup", 1)[0]
        if base_key in seen_sources:
            continue
        seen_sources.add(base_key)
        text = str(ex.get("text") or "").strip()
        dur = float(ex.get("duration") or 0.0)
        codes = ex["codes"]
        if codes.ndim != 2 or codes.shape[1] != cfg.n_codebooks or codes.shape[0] < 6:
            continue
        plain, classes, _ = _classify_clip(text, dur)
        if not classes:
            continue
        t_ids = superbpe_text_ids(plain, tok_spec)
        if len(t_ids) < 3:
            continue
        total_len = cfg.condition_count + len(t_ids) + int(codes.shape[0])
        if total_len > cfg.max_seqlen:
            continue
        dedup_items.append({
            "source": base_key,
            "speaker": str(ex["speaker"]),
            "text_ids": t_ids,
            "codes": codes.to(torch.int32),
            "classes": classes,
            "total_len": total_len,
        })
    del payload, raw_examples

    spk_neu_counts = Counter(it["speaker"] for it in dedup_items if "neutral" in it["classes"])
    valid_speakers = {s for s, n in spk_neu_counts.items() if n >= 2}
    items = [it for it in dedup_items if it["speaker"] in valid_speakers]
    print(f"[steer-ml] deduped {n_raw} -> {len(seen_sources)} unique -> {len(items)} clips across {len(valid_speakers)} spks", flush=True)

    unknown_cond_rows = {i: int(cfg.condition_bucket_counts[i]) for i in range(cfg.condition_count)}

    def build_ids(item: dict[str, Any]) -> tuple[torch.Tensor, int, int]:
        t_ids = item["text_ids"]
        codes = item["codes"]
        T = int(codes.shape[0])
        prompt_len = cfg.condition_count + len(t_ids)
        rows = torch.full((prompt_len + T, cfg.n_codebooks + 1), cfg.audio_pad_id, dtype=torch.long)
        rows[:, cfg.n_codebooks] = cfg.text_vocab
        rows[cfg.condition_count : prompt_len, cfg.n_codebooks] = torch.tensor(t_ids, dtype=torch.long)
        rows[prompt_len:, : cfg.n_codebooks] = shear(codes, cfg.audio_pad_id).to(torch.long)
        return rows, prompt_len, T

    use_fla = False
    fla_fn = None
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        fla_fn = chunk_gated_delta_rule
        use_fla = True
    except Exception:
        pass

    def _batched_rope(x: torch.Tensor, theta: float) -> torch.Tensor:
        B, L, H, hd = x.shape
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        freqs = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
        angles = pos[:, None] * freqs[None, :]
        cos = angles.cos()[None, :, None, :]
        sin = angles.sin()[None, :, None, :]
        pairs = x.float().reshape(B, L, H, hd // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)

    target_set = set(TARGET_LAYERS)

    @torch.no_grad()
    def forward_attn_outs_batched(ids_batch: torch.Tensor, allow_fla: bool) -> dict[int, torch.Tensor]:
        B, L, _ = ids_batch.shape
        embedders = model.multi_embedder.embedders
        x = sum(F.embedding(ids_batch[:, :, cb], embedders[cb].weight) for cb in range(cfg.n_codebooks + 1))
        for table in range(cfg.condition_count):
            x[:, table, :] = model.condition_embeddings[table].weight[cfg.condition_bucket_counts[table]]
        x = F.rms_norm(x, (cfg.dim,), eps=cfg.norm_eps)

        sources = [x]
        queries = model.block_attnres_queries
        captured: dict[int, torch.Tensor] = {}

        def route(srcs: list[torch.Tensor], q_vec: torch.Tensor) -> torch.Tensor:
            bank = torch.stack(srcs, dim=0)
            keys = F.rms_norm(bank, (cfg.dim,), eps=cfg.norm_eps)
            scores = (keys * q_vec.view(1, 1, 1, cfg.dim)).sum(-1, dtype=torch.float32)
            weights = scores.softmax(0).to(bank.dtype)
            return (bank * weights.unsqueeze(-1)).sum(0)

        for layer in range(MAX_LAYER + 1):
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
                        q.to(attn_in.dtype), k.to(attn_in.dtype), v.to(attn_in.dtype),
                        g=g_log, beta=beta.to(attn_in.dtype), scale=hd**-0.5, use_qk_l2norm_in_kernel=False,
                    )
                    recurrent = rec.to(attn_in.dtype)
                else:
                    decay = torch.exp(g_log)
                    state = torch.zeros(B, heads, hd, hd, dtype=torch.float32, device=attn_in.device)
                    outs = []
                    scale = hd**-0.5
                    for t_step in range(L):
                        state = state * decay[:, t_step, :, None, None]
                        kt = k[:, t_step]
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

            if layer in target_set:
                captured[layer] = attention.float()
            if layer == MAX_LAYER:
                return captured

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

        return captured

    # Strict 5-clip numerical parity check across ALL 4 target layers
    probe_items = items[:5]
    probe_built = [build_ids(it) for it in probe_items]
    oracle_pooled: dict[int, list[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
    for rows, p_len, T in probe_built:
        cap_dict: dict[str, np.ndarray] = {}
        model.forward(rows, LMCache(), speaker_rows=None, condition_rows=unknown_cond_rows, capture=cap_dict)
        for L in TARGET_LAYERS:
            oracle_pooled[L].append(cap_dict[f"attn_out_{L}"][p_len : p_len + T].mean(axis=0))

    max_l = max(r.shape[0] for r, _, _ in probe_built)
    pad_batch = torch.full((len(probe_built), max_l, cfg.n_codebooks + 1), cfg.audio_pad_id, dtype=torch.long, device="cuda")
    pad_batch[:, :, cfg.n_codebooks] = cfg.text_vocab
    for bi, (rows, _, _) in enumerate(probe_built):
        pad_batch[bi, : rows.shape[0]] = rows.to("cuda")

    def _check_parity(allow_fla: bool) -> tuple[bool, dict[str, dict[str, float]]]:
        fast_out = forward_attn_outs_batched(pad_batch, allow_fla=allow_fla)
        per_layer: dict[str, dict[str, float]] = {}
        all_ok = True
        for L in TARGET_LAYERS:
            arr_L = fast_out[L].cpu().numpy()
            max_diff, min_cos = 0.0, 1.0
            for bi, (_, p_len, T) in enumerate(probe_built):
                got = arr_L[bi, p_len : p_len + T].mean(axis=0)
                ref = oracle_pooled[L][bi]
                max_diff = max(max_diff, float(np.max(np.abs(got - ref))))
                cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
                min_cos = min(min_cos, cos)
            ok = (max_diff < 5e-3) and (min_cos > 0.9995)
            all_ok = all_ok and ok
            per_layer[f"L{L}"] = {"max_abs_diff": round(max_diff, 6), "min_cos": round(min_cos, 6), "passed": ok}
        print(f"[steer-ml] parity(allow_fla={allow_fla}): {per_layer}", flush=True)
        return all_ok, per_layer

    parity_ok, parity_report = (False, {})
    if use_fla:
        parity_ok, parity_report = _check_parity(True)
        if not parity_ok:
            use_fla = False
    if not parity_ok:
        parity_ok, parity_report = _check_parity(False)
        if not parity_ok:
            raise RuntimeError(f"Parity failed on layers: {parity_report}")

    # Single batched extraction pass capturing all 4 layers simultaneously
    items.sort(key=lambda x: x["total_len"])
    BATCH_SIZE = 32
    t_ext = time.monotonic()
    ALL_CLASSES = ("neutral", "expressive.61b_acting", "delivery.whisper", "delivery.urgent_shout", "delivery.irony_warm", "delivery.paralinguistic")
    spk_sums: dict[int, dict[str, dict[str, list[Any]]]] = {L: {c: {} for c in ALL_CLASSES} for L in TARGET_LAYERS}
    neu_norms: dict[int, list[float]] = {L: [] for L in TARGET_LAYERS}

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

        outs_b = forward_attn_outs_batched(ids_b, allow_fla=use_fla)
        for L in TARGET_LAYERS:
            a_b = outs_b[L]
            pooled = torch.empty((B, cfg.dim), dtype=torch.float64)
            for bi, (_, p_len, T) in enumerate(built):
                pooled[bi] = a_b[bi, p_len : p_len + T].mean(dim=0).double().cpu()
            pooled_np = pooled.numpy()
            for bi, it in enumerate(batch):
                vec = pooled_np[bi]
                spk = it["speaker"]
                if "neutral" in it["classes"]:
                    neu_norms[L].append(float(np.linalg.norm(vec)))
                for c_name in it["classes"]:
                    slot = spk_sums[L][c_name].get(spk)
                    if slot is None:
                        spk_sums[L][c_name][spk] = [vec.copy(), 1]
                    else:
                        slot[0] += vec
                        slot[1] += 1

        done = min(start + BATCH_SIZE, n_items)
        if done == n_items or (start // BATCH_SIZE) % 50 == 0:
            el = max(1e-6, time.monotonic() - t_ext)
            print(f"[steer-ml] extracted {done}/{n_items} clips ({done/el:.1f} clips/s)", flush=True)

    extract_s = time.monotonic() - t_ext

    # Compute speaker-centered vectors & stats per layer
    DIRECTIONS = [
        ("expressive.61b_acting", "expressive", "61b_acting"),
        ("delivery.whisper", "delivery", "whisper"),
        ("delivery.urgent_shout", "delivery", "urgent_shout"),
        ("delivery.irony_warm", "delivery", "irony_warm"),
        ("delivery.paralinguistic", "delivery", "paralinguistic"),
    ]
    dir_ids = [d[0] for d in DIRECTIONS]
    out_dir = ckpt_dir / "multilayer"
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_env = {**os.environ, "PYTHONPATH": "/opt/ZONOS3-Mini/model/src" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}

    whisper_vecs: dict[int, np.ndarray] = {}
    layer_reports: dict[str, Any] = {}

    for L in TARGET_LAYERS:
        src_idx = 2 * L + 1
        neu_mean_norm = float(np.mean(neu_norms[L]))
        neu_means = {spk: s_vec / cnt for spk, (s_vec, cnt) in spk_sums[L]["neutral"].items() if cnt >= 2}
        rng = random.Random(SEED)
        vecs: dict[str, np.ndarray] = {}
        dstats: dict[str, Any] = {}

        for did, _, _ in DIRECTIONS:
            pos_map = spk_sums[L][did]
            shared = sorted(s for s in pos_map if s in neu_means)
            deltas = [pos_map[s][0] / pos_map[s][1] - neu_means[s] for s in shared]
            mean_diff = np.mean(np.stack(deltas, axis=0), axis=0).astype(np.float64)
            shuf = list(shared)
            rng.shuffle(shuf)
            mid = len(shuf) // 2
            h1 = np.mean([pos_map[s][0] / pos_map[s][1] - neu_means[s] for s in shuf[:mid]], axis=0)
            h2 = np.mean([pos_map[s][0] / pos_map[s][1] - neu_means[s] for s in shuf[mid:]], axis=0)
            split_cos = float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-12))
            v_f32 = np.ascontiguousarray(mean_diff, dtype=np.float32)
            norm = float(np.linalg.norm(v_f32))
            vecs[did] = v_f32
            dstats[did] = {
                "n_speakers": len(shared),
                "l2_norm": round(norm, 6),
                "relative_shift_pct": round(100.0 * norm / max(1e-9, neu_mean_norm), 3),
                "split_half_speaker_cos": round(split_cos, 5),
            }

        # Orthogonalize expressive.61b_acting against delivery.whisper
        raw_act = vecs["expressive.61b_acting"].astype(np.float64)
        wh = vecs["delivery.whisper"].astype(np.float64)
        wh_u = wh / (float(np.linalg.norm(wh)) + 1e-12)
        orth_act = np.ascontiguousarray(raw_act - float(np.dot(raw_act, wh_u)) * wh_u, dtype=np.float32)
        vecs["expressive.61b_acting"] = orth_act
        dstats["expressive.61b_acting"]["l2_norm_orth"] = round(float(np.linalg.norm(orth_act)), 6)

        whisper_vecs[L] = vecs["delivery.whisper"]
        entry: dict[str, Any] = {
            "layer": L,
            "source_index": src_idx,
            "source_name": f"L{L}.attn",
            "neutral_mean_l2_norm": round(neu_mean_norm, 6),
            "directions": dstats,
        }

        if L == 9:
            cos_ref = float(
                np.dot(vecs["delivery.whisper"], ref_l9_whisper)
                / (np.linalg.norm(vecs["delivery.whisper"]) * np.linalg.norm(ref_l9_whisper) + 1e-12)
            )
            ratio_ref = float(np.linalg.norm(vecs["delivery.whisper"]) / (np.linalg.norm(ref_l9_whisper) + 1e-12))
            entry["ref_l9_crosscheck"] = {"cosine": round(cos_ref, 6), "norm_ratio": round(ratio_ref, 6)}
            print(f"[steer-ml] L9 crosscheck vs steer_v15.gguf: cos={cos_ref:.6f} norm_ratio={ratio_ref:.6f}", flush=True)
            assert cos_ref >= 0.9999 and 0.999 <= ratio_ref <= 1.001, f"L9 mismatch: cos={cos_ref} ratio={ratio_ref}"
        else:
            # Build & validate standalone GGUF bundle for this layer
            stage = pathlib.Path(f"/tmp/steer_v15_L{L}")
            if stage.exists():
                shutil.rmtree(stage)
            exp_dir = stage / "v15_expressive"
            del_dir = stage / "v15_delivery"
            exp_dir.mkdir(parents=True, exist_ok=True)
            del_dir.mkdir(parents=True, exist_ok=True)
            np.save(exp_dir / "61b_acting.npy", vecs["expressive.61b_acting"])
            (exp_dir / "manifest.json").write_text(json.dumps({
                "dim": 1024, "space": "attnres_source", "source_index": src_idx, "source_name": f"L{L}.attn",
                "prompt_conditioning": "speaker_row=no,condition_rows=3:unknown", "center": "speaker",
                "checkpoint": "/vol/checkpoints/v15/v15-model.safetensors",
                "directions": {"61b_acting": {"file": "61b_acting.npy", "kind": "named", "norm": float(np.linalg.norm(vecs["expressive.61b_acting"]))}},
            }, indent=2) + "\n", encoding="utf-8")
            del_dirs = {}
            for short in ("whisper", "urgent_shout", "irony_warm", "paralinguistic"):
                np.save(del_dir / f"{short}.npy", vecs[f"delivery.{short}"])
                del_dirs[short] = {"file": f"{short}.npy", "kind": "named", "norm": float(np.linalg.norm(vecs[f"delivery.{short}"]))}
            (del_dir / "manifest.json").write_text(json.dumps({
                "dim": 1024, "space": "attnres_source", "source_index": src_idx, "source_name": f"L{L}.attn",
                "prompt_conditioning": "speaker_row=no,condition_rows=3:unknown", "center": "speaker",
                "checkpoint": "/vol/checkpoints/v15/v15-model.safetensors",
                "directions": del_dirs,
            }, indent=2) + "\n", encoding="utf-8")
            bundle_json = stage / "bundle.json"
            bundle_json.write_text(json.dumps({
                "name": f"v15_61b_acting_L{L}",
                "sets": {"expressive": "v15_expressive", "delivery": "v15_delivery"},
                "timing": {"delivery.whisper": [[0.0, 1.0], [1.0, 1.076], [2.0, 1.121], [4.0, 1.104]]},
                "steer_release": {"onset_seconds": 3.5, "ramp_seconds": 1.0, "hold": 0.4, "exempt": ["delivery.whisper"]},
                "ui": {
                    "groups": [{"id": "expressive", "label": "61B Acting", "hue": "c6"}, {"id": "delivery", "label": "Delivery", "hue": "c5"}],
                    "controls": [
                        {"id": "61b_acting", "label": "61B Acting", "type": "unipolar", "group": "expressive", "map": {"+": {"expressive.61b_acting": 1}}, "range": [0, 3], "safe": [0, 1.5], "collapse": None, "spannable": True, "identity": None, "effect": f"L{L}.attn expressive"},
                        {"id": "whisper", "label": "Whisper", "type": "unipolar", "group": "delivery", "map": {"+": {"delivery.whisper": 1}}, "range": [0, 3], "safe": [0, 1.8], "collapse": None, "spannable": True, "identity": None, "effect": f"L{L}.attn whisper"},
                        {"id": "urgent_shout", "label": "Urgent / Shout", "type": "unipolar", "group": "delivery", "map": {"+": {"delivery.urgent_shout": 1}}, "range": [0, 3], "safe": [0, 1.6], "collapse": None, "spannable": True, "identity": None, "effect": f"L{L}.attn urgent"},
                        {"id": "irony_warm", "label": "Irony / Warm", "type": "unipolar", "group": "delivery", "map": {"+": {"delivery.irony_warm": 1}}, "range": [0, 3], "safe": [0, 1.6], "collapse": None, "spannable": True, "identity": None, "effect": f"L{L}.attn irony"},
                        {"id": "paralinguistic", "label": "Paralinguistic", "type": "unipolar", "group": "delivery", "map": {"+": {"delivery.paralinguistic": 1}}, "range": [0, 3], "safe": [0, 1.5], "collapse": None, "spannable": True, "identity": None, "effect": f"L{L}.attn paralinguistic"},
                    ],
                    "accents": [], "presets": {}, "preview_text": "Wait a second, I think the hallway mic is still on.",
                    "request_defaults": {"speaker_mode": "embedding"}, "identity_threshold": 0.8,
                },
            }, indent=2) + "\n", encoding="utf-8")
            lb = load_bundle(bundle_json)
            assert lb.hidden_sources == [src_idx]
            out_gguf = out_dir / f"steer_v15_L{L}.gguf"
            subprocess.run(
                [sys.executable, "/opt/ZONOS3-Mini/tools/convert_gguf.py", "steer", str(bundle_json), "-o", str(out_gguf)],
                env=conv_env, capture_output=True, text=True, check=True,
            )
            r = gguf_mod.GGUFReader(str(out_gguf))
            assert list(r.fields["zonos3_steer.set.sources"].contents()) == [src_idx, src_idx]
            assert list(r.fields["zonos3_steer.direction.ids"].contents()) == dir_ids
            entry["gguf"] = {
                "volume_path": str(out_gguf),
                "bytes": out_gguf.stat().st_size,
                "sha256": _sha256(out_gguf),
            }
            print(f"[steer-ml] built {out_gguf.name} ({entry['gguf']['bytes']} B, src={src_idx}, wh_l2={dstats['delivery.whisper']['l2_norm']:.5f}, sh_cos={dstats['delivery.whisper']['split_half_speaker_cos']:.4f})", flush=True)

        layer_reports[f"L{L}"] = entry

    # Cross-layer whisper cosine similarity matrix
    cross_cos: dict[str, dict[str, float]] = {}
    for l1 in TARGET_LAYERS:
        v1 = whisper_vecs[l1].astype(np.float64)
        n1 = float(np.linalg.norm(v1)) + 1e-12
        cross_cos[f"L{l1}"] = {}
        for l2 in TARGET_LAYERS:
            v2 = whisper_vecs[l2].astype(np.float64)
            n2 = float(np.linalg.norm(v2)) + 1e-12
            cross_cos[f"L{l1}"][f"L{l2}"] = round(float(np.dot(v1, v2) / (n1 * n2)), 5)

    total_s = time.monotonic() - t0
    report = {
        "schema": "voiceai.steer_v15_multilayer_report/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": f"{gpu_name} (sm_{cap[0]}{cap[1]})",
        "use_fla_gdn": use_fla,
        "parity": parity_report,
        "clips_extracted": n_items,
        "qualifying_speakers": len(valid_speakers),
        "layers": layer_reports,
        "whisper_cross_layer_cosine": cross_cos,
        "timing_s": {"extraction_s": round(extract_s, 2), "total_s": round(total_s, 2)},
        "est_modal_l4_usd": round((total_s / 3600.0) * L4_HOURLY_USD, 4),
    }
    (out_dir / "steer_v15_multilayer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(f"[steer-ml] DONE total={total_s:.1f}s est_usd=${report['est_modal_l4_usd']:.4f}", flush=True)
    return report


@app.local_entrypoint()
def main(out_report: str = "benchmarks/results/steer_v15_multilayer_report.json") -> None:
    report = extract_multilayer.remote()
    out_p = pathlib.Path(out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out_p}")
