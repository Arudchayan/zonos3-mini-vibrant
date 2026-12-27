# `zonos3-lean` Upstream PR Plan → `Zyphra/ZONOS3-Mini` (`servers/ggml`)

Source patch: `E:\C-overflow\voiceai-bench\bin\zonos3-lean\changes.patch` (**32,174 bytes**, 8 modified files).

## Files Modified (8)
1. `servers/ggml/src/server/scheduler.cpp`
2. `servers/ggml/src/zac.cpp`
3. `servers/ggml/src/zonos3-graph.cpp`
4. `servers/ggml/src/zonos3.cpp`
5. `servers/ggml/src/zonos3.h`
6. `servers/ggml/ggml/src/ggml-cpu/ggml-cpu.c`
7. `servers/ggml/ggml/src/ggml-cpu/vec.cpp`
8. `servers/ggml/ggml/src/ggml-cpu/repack.cpp`

## Environment Flags Added (11)
| Flag | Purpose | PR Split |
|---|---|---|
| `VOICEAI_REPACK_FILE`, `VOICEAI_REPACK_SAVE`, `VOICEAI_REPACK_PREFETCH` | `VAIRPK01` pre-repacked mmap MoE expert bank (`405 MiB`, fast cold start & low RSS) | PR #1: Expert repack cache |
| `VOICEAI_ROUTE` | Custom routing / dispatch optimization | PR #2: CPU dispatch tuning |
| `VOICEAI_KV_LADDER` | Stepped KV-cache capacity ladder to avoid oversized allocations | PR #3: KV ladder & short-ctx |
| `VOICEAI_BIG_CTX`, `VOICEAI_LAST_ROW` | Context sizing & last-row decode skip | PR #3: KV ladder & short-ctx |
| `VOICEAI_THREADS`, `VOICEAI_SOLO`, `VOICEAI_SPIN` | Thread-pool pinning & low-overhead spin control | PR #2: CPU dispatch tuning |
| `VOICEAI_NO_STREAM_REUSE` | Toggle for GPU ZAC stream/graph reuse (default on) | PR #4: ZAC GPU stream reuse |

## Verified Local Performance (`r4_tuned_gpu`, Dell G15 `i5-11400H` / `RTX 3050 4 GB`, 100% Defender host CPU)
- `120/120` OK, **`0` stalls**, **`129 ms` raw TTFA p50**, **`0.28×` RTF p50**, **`792.6 MiB` peak RSS**, **`159 MiB` VRAM delta** (`44.1 kHz`).
- CPU-only (`r4_stock_cpu`): `205 ms` raw TTFA p50, `0.48×` RTF p50, `873.3 MiB` peak RSS.

## Pre-PR Checklist
- [ ] Re-prefix `VOICEAI_*` flags to neutral upstream `ZONOS3_*` names (or CLI flags) and document defaults in `servers/ggml/README.md`.
- [ ] Split into the 4 focused PRs above with `zonos3-perplexity` parity checks and clean CMake build on Windows + Linux.
- [ ] Keep `VAIRPK01` format versioned with SHA/magic check so updated fine-tuned backbones regenerate `experts.bin` safely.
