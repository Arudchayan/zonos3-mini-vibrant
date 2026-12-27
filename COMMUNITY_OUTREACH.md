# Community & Zyphra Outreach Drafts (`ZONOS3-Mini-Vibrant`)

> **Status:** Drafts only. Nothing has been posted.

---

## 1. Automatic Hugging Face Lineage (No Message Needed)

The HF Model Card (`release/hf_v1/README.md`) sets:

```yaml
base_model:
  - Zyphra/ZONOS3-Mini
  - Zyphra/ZONOS3-Small
base_model_relation: finetune
pipeline_tag: text-to-speech
license: apache-2.0
```

This cleanly registers the derivative model under both `Zyphra/ZONOS3-Mini` and `Zyphra/ZONOS3-Small` model trees on Hugging Face so Zyphra engineers and users browsing the ecosystem can discover it organically.

---

## 2. Hugging Face Discussion Post — `Zyphra/ZONOS3-Mini`

**Title:** Community Apache-2.0 distillation: `ZONOS3-Mini-Vibrant` + `L9.attn` 5-direction `steer_v15.gguf` (edge GGUF benchmarks & open caveats)

> Hi Zyphra team and community — thank you for open-sourcing `ZONOS3-Mini`, `ZONOS3-Small`, and the `servers/ggml` runtime (the direct un-delayed ZAC-1 codes and `steer.gguf` design made this straightforward to build on).
>
> I'm sharing an Apache-2.0 expressive distillation experiment built for local/edge voice agents (`Dell G15`, `RTX 3050 4 GB`, `--batch 1`):
> - **Weights + steering:** `https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant` (`v15-q4_0-exp-q8_0-mix.gguf` at `632.71 MiB`, `v15-q8_0.gguf`, and a V1.5-native 5-direction `steer_v15.gguf` at `L9.attn` / `source_index=19`, `25 KB`, plus a stdlib `tag_steer_adapter.py`).
> - **Training recipe:** `2,400` Full-Muon steps (`$2.45` A100-80GB) on `20,414` balanced ZAC-1 synthetic examples (`16,304` unique before upsampling) from `Zyphra/ZONOS3-Small` + `12%` CC-BY-4.0 real human speech (LibriTTS-R + HiFi-TTS, excluded from the scrubbed synthetic dataset).
> - **Public head-to-head (single-batch L4 scoring, `1,140` clips; teacher ran at `reference_cfg=1.35` across all 380 prompts, not ablated at `1.0`):** On EmergentTTS-Eval (`n=180`), `v15_mix` moves WeSpk `0.7883 → 0.8406` (`39.2%` of the 61B teacher gap), Audiobox CE `6.1981 → 6.2849` (`97.4%` of gap), and beats the neutral 61B teacher on UTMOSv2 (`3.6302` vs `3.4476`) and Audiobox PQ (`7.9384` vs `7.8655`). On Seed-TTS-eval EN (`n=200`), WER drops `0.0178 → 0.0164` and CE/PQ improve `+0.1905 / +0.2499` vs stock.
> - **Edge speed (`RTX 3050 4 GB`, `--batch 1`):** `0.22–0.26×` RTF p50, `128–143 ms` raw TTFA p50, `833–864 MiB` peak RSS, zero shared-VRAM spill.
> - **Known caveats:** Our blind podium deck (`24` cards: `v15_steer_s1` `13–2` vs stock, `6–7` vs 61B teacher) currently has `n=1` listener with expressive `cue_hit` unrated, and our strict locked ITU-R BS.1770 LUFS whisper gate fails because K-weighting boosts 1–4 kHz unvoiced whisper energy (even the 61B teacher hits positive `dLUFS` on `wyatt_07`). We're opening a `$0` blind podium Space (`https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium`) to collect multi-rater JSON ratings.
>
> Would love any feedback from the ZONOS3 team on `steer.gguf` calibration conventions or the `teacher` `reference_cfg` comparison. Full paper, raw JSONs, and checksums are in the repo.

---

## 3. Concise GitHub Issue / PR Suggestion — `Zyphra/ZONOS3`

**Title:** `servers/ggml`: observations on `convert_gguf.py steer`, client-side calibration, and bounded `partial_graphs` LRU caching

> Hi folks — while shipping a local `servers/ggml` distillation (`ZONOS3-Mini-Vibrant`) on Windows `RTX 3050 4 GB`, a few small, concrete observations stood out that might be useful upstream:
>
> 1. **`tools/convert_gguf.py` (`lm` / `steer`) & `servers/ggml/src/zonos3-steer.cpp` (`zonos3-steer.h`):** The `zonos3_steer.set.calibrations` contract (raw doses kept untouched server-side, `by_speaker` served via `/v2/controls` for client-side application) worked cleanly with zero C++ rebuild for our fine-tuned `L9.attn` (`source_index=19`) 5-direction bundle. A tiny docs example showing a minimal standalone client applying `by_speaker` + `steer_release` + `generate.cpp:431,439` CFG guards (never combining `speaker_cfg_scale` and `controls_cfg_scale`) would save downstream builders from subtle bugs.
> 2. **`zac.cpp` `partial_graphs` cache & VRAM growth on WDDM:** In our downstream `zonos3-lean` fork (`changes.patch`), `m.graphs` is pruned to ramp shapes `{1, 2, 4, 8, 15}` on flush, whereas `partial_graphs` (`std::map<std::tuple<const zac_model *, int, int, std::vector<bool>>, std::shared_ptr<zac_model::zac_graph>>`) has no bounded LRU eviction, and both the stale-`kv_id` sweep and flush prune are gated on `stream_reuse()` (cleared otherwise only on model unload).
>    - Note: in a 36-clip A/B (`--batch 1`, `--zac-gpu`), disabling stream reuse (`VOICEAI_NO_STREAM_REUSE=1`) did **not** change `peak_dedicated_mib` (`672.8 MiB` in both arms; `26.0 MiB` shared, `spill=False`), though `delta_vram_mib` dropped `-75.0 MiB` (`758 → 683 MiB`) and `rtf_p50` moved `0.29 → 0.26`. So `partial_graphs` eviction is good hygiene for long-lived servers rather than the sole driver of WDDM dedicated VRAM growth.
> 3. **Optional `servers/ggml` PR split:** If there's interest, I can re-prefix our `zonos3-lean` changes (`VOICEAI_*` → `ZONOS3_*`) and submit them as 4 small PRs (repack cache, CPU dispatch flags, KV ladder/short-ctx, ZAC stream reuse) with parity checks.
>
> Happy to open whichever subset would be most helpful to review.

---

## 4. X / Bluesky Draft (Short Thread)

**Post 1:**
> Released **ZONOS3-Mini-Vibrant** (Apache-2.0): distilling `Zyphra/ZONOS3-Small` (61B MoE) → `ZONOS3-Mini` in 44.1 kHz ZAC-1 token space for edge voice agents (`$2.45` A100-80GB).
>
> On an RTX 3050 4 GB laptop (`633 MiB` Q4/Q8-mix GGUF):
> - `128–143 ms` raw TTFA p50 · `0.22–0.26×` RTF p50 · `0` shared-VRAM spill
> - EmergentTTS-Eval (`n=180`): recovers `39.2%` WeSpk gap & `97.4%` Audiobox CE gap vs neutral 61B teacher
>
> Caveats & weights: `https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant`

**Post 2:**
> Paired with a 25 KB V1.5-native 5-direction `steer_v15.gguf` (`L9.attn`):
> - Whisper transfers zero-shot to 20 unseen LibriSpeech speakers (`Δtilt -1.2 → -18.2 dB`)
> - 24-card blind podium (`n=1` listener so far): `13–2` vs stock (`p=0.007`), `6–7` vs 61B teacher (`p=1.0`)
>
> Help us expand beyond `n=1` in the free CPU blind Space: `https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium`
> Big thanks to @ZyphraAI for open-sourcing ZONOS3!

---

## 5. Reddit Draft (`r/LocalLLaMA` / `r/MachineLearning`)

**Title:** `[P] ZONOS3-Mini-Vibrant (Apache-2.0): Distilling 61B ZONOS3-Small into a 633 MiB edge GGUF + 25 KB steering bundle ($2.45 train, benchmarks & caveats)`

> I distilled Zyphra's `ZONOS3-Small` (61B MoE, Apache-2.0) into `ZONOS3-Mini` directly on un-delayed 15 Hz ZAC-1 codes (`44.1 kHz`) + `12%` CC-BY-4.0 real speech (`LibriTTS-R` / `HiFi-TTS`, not redistributed), plus a 25 KB V1.5-native `steer_v15.gguf` (`L9.attn`).
>
> **Why it's interesting:** Runs locally on a Dell G15 (`i5-11400H`, `RTX 3050 4 GB`, `--batch 1`) at **`128–143 ms` raw TTFA p50**, **`0.22–0.26×` RTF p50**, **`833–864 MiB` peak RSS**, and **`0` shared-VRAM spill**. Training was `$2.45` on a single A100-80GB (`2,400` Full-Muon steps, val loss `5.1552 → 4.1066`).
>
> **Head-to-head vs neutral 61B Teacher (single-batch Modal L4, `1,140/1,140` non-null):**
> - **EmergentTTS-Eval (`n=180`):** WeSpk `0.7883 → 0.8406` (vs teacher `0.9216`, `39.2%` gap recovered), Audiobox CE `6.1981 → 6.2849` (vs `6.2872`, `97.4%` gap), UTMOSv2 `3.6302` (vs teacher `3.4476`), Audiobox PQ `7.9384` (vs teacher `7.8655`).
> - **Seed-TTS-eval EN (`n=200`):** WER `0.0178 → 0.0164`, Audiobox CE `+0.1905` (`p=1.9e-16`), PQ `+0.2499` (`p=3.0e-9`).
> - **Zero-shot whisper steering:** `real_human_20` whisper `Δtilt` moves `stock -1.20 dB → v15_mix -9.46 dB → v15_steer -18.20 dB`.
> - **Blind podium (`24` cards, `n=1` listener):** `v15_steer_s1` vs stock `13–2` (`p=0.0074`), vs 61B teacher `6–7` (`p=1.0`).
>
> **Limitations and failed checks:**
> - Locked LUFS whisper gate fails (`2/5, 2/5, 3/5`) because ITU-R BS.1770 K-weighting boosts 1–4 kHz unvoiced whisper energy; acoustic tilt diagnostic passes on `s1` (`4/5`) and `s3` (`5/5`).
> - The unsteered real-human check failed aggregate `real_human_20` WeSpk (`0.6143 < 0.667`) because actually whispering drops unvoiced ResNet34 similarity (`0.4389` vs `0.6881`).
> - Blind rating is currently `n=1` with `cue_hit` unrated — we built a `$0` HF Space for community multi-rater validation.
> - Teacher ran at `reference_cfg=1.35` across all 380 prompts (not yet ablated at `1.0`).
>
> Links: Model `https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant` · Paper `PAPER.md` · `$0` Blind Space `https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium` · Repro/Checksums `https://github.com/arudchayan/zonos3-mini-vibrant`. All credit to Zyphra for the Apache-2.0 base/teacher models and MIT `ZONOS3` runtime.
