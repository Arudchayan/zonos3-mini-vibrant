# SW Latency, VRAM & Production Architecture Audit — V1.5 + `steer_v15.gguf`

**Scope & Mode:** Read-only forensic audit of `src/voiceai/*`, `benchmarks/*`, `E:\C-overflow\voiceai-bench\bin\zonos3-lean\changes.patch`, and `E:\C-overflow\zonos3-mini` / `build\zonos3-vulkan` C++ sources. No source files, lockfiles, or binaries were modified; no local TTS synthesis was executed.

**Hardware Baseline:** Windows 11 Home · Intel Core i5-11400H (6C/12T, AVX-512) · 32 GB RAM · RTX 3050 Laptop (4,096 MiB VRAM).

**Evaluated Stack (Wave 3 / Wave 3.5):**
- Binary: `E:\C-overflow\voiceai-bench\bin\zonos3-lean\zonos3-server.exe` (bundle SHA-256 `f83506e23977f689f09deafca22e8f8491d8d348b134172e3102ae0d517af42f`, matching `src/voiceai/tts/zonos_server.py:42`).
- Backbone: `v15-q4_0-exp-q8_0-mix.gguf` (`663,444,480 B` / `632.71 MiB`, SHA-256 `334e47df523239c0d859bb65cef6d64abfbf28caee4bcf85ce2e777ab93eb3bb`, 64-block sample `2079e1b016099eda744bdab6249b67efec5ed8f5686c5908434ebf83e3ed3fcb`).
- Repacked experts: `v15-q4_0-exp-q8_0-mix.experts.bin` (`424,738,816 B` / `405.06 MiB`, SHA-256 `e253b67323ca3052b431e33e61f5057339c75937231699222c12c863b70ebfa7`).
- Steering bundle: `steer_v15.gguf` (`25,152 B` / `24.56 KiB`, SHA-256 `432b180591463d15586f2c4151971a5d6b984f477e47f6e5c0f152175be0043b`).
- Calibration: `benchmarks/results/steer_v15_wave3_cal.json` (`dose_scale=1.0`, `temperature=0.25`, `expressive_temperature=null`).
- Flags: `--cpu --batch 1 --zac-threads 1 --zac-gpu --max 450 --stream-decode-default prefix`, `VOICEAI_ZONOS3_SHORT_KV=1`, `VOICEAI_ZONOS3_LAZY_ROWS=1`, `VOICEAI_THREADS=3`, `ZONOS3_SILENCE_PREFILL_FRAMES=3`, `compressor="relaxed"` (`silence_db=-58.0`, `target_gap_ms=500.0`).

---

## 1. End-to-End Latency & Memory Budget Breakdown

All metrics below are extracted directly from the recorded raw JSON artifacts (`data/voice_lab/eval_v1_runs/*/results.json`, `benchmarks/results/v15_wave3_gate.json`, `benchmarks/results/wave3_dose_sanity.json`, and `benchmarks/results/wave35_vram_ab.json`).

### 1.1 Cross-Run Summary Table

| Run ID | n | TTFA raw p50 / p95 (ms) | TTFA audible p50 (ms) | Playable 120 ms p50 (ms) | RTF p50 / p95 | CPU s / audio s (p50) | Stalls | Steady Peak RSS (MiB) | Monitor Peak RSS (MiB) | Peak Ded. VRAM (MiB) | Peak Shared (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r4_stock_cpu` (baseline CPU ZAC) | 120 | 204.81 / 282.15 | 494.58 | 336.06 | 0.48 / 0.64 | 2.57 | 26 | 873.3 | 900.0 | — (CPU) | — (CPU) |
| `r4_stock_gpu` (stock GPU ZAC) | 120 | 123.15 / 174.37 | 407.25 | 255.68 | 0.28 / 0.43 | 0.77 | 0 | 747.7 | 755.4 | n/r | n/r |
| `r4_sw_comp_relaxed` | 36 | 122.38 / 154.16 | 417.12 | 259.18 | 0.30 / 0.41 | 0.80 | 1 | 699.1 | 707.5 | n/r | n/r |
| `v15_2400_tagdec_sw36` (unsteered V1.5) | 36 | 119.82 / 162.88 | 290.52 | 202.42 | 0.24 / 0.42 | 0.81 | 0 | 842.2 | 852.8 | 371.4 | 26.0 |
| `v15_steer_s1` (full V1.5 + `steer_v15`) | 120 | 143.12 / 193.75 | 324.02 | 250.30 | 0.26 / 0.37 | 0.80 | 0 | 836.7 | 847.7 | 479.0 | 26.0 |
| `v15_steer_s2` (full V1.5 + `steer_v15`) | 120 | 134.65 / 180.05 | 314.71 | 232.97 | 0.24 / 0.37 | 0.74 | 0 | 823.4 | 832.7 | 357.4 | 26.0 |
| `v15_steer_s3` (full V1.5 + `steer_v15`) | 120 | 128.25 / 181.36 | 312.80 | 216.94 | 0.22 / 0.36 | 0.71 | 0 | 854.5 | 863.8 | 582.1 | 26.0 |
| `wave3_dose_sanity` (no `short_ack`, cold repack) | 65 | — | — | — | — | — | — | 781.1–783.5 | **1,027.7** | 220.4 | 18.0 |
| `wave35_vram_ab` (`NO_STREAM_REUSE=0`) | 36 | 144.61 / 203.06 | — | 245.81 | 0.29 / 0.46 | — | 0 | 793.3 (`p50=782.9`) | 802.6 | **672.8** | 26.0 |
| `wave35_vram_ab` (`NO_STREAM_REUSE=1`) | 36 | 142.78 / 181.22 | — | 238.58 | 0.26 / 0.44 | — | 0 | 787.4 (`p50=781.3`) | 794.8 | **672.8** | 26.0 |

*Notes:*
- `shared_vram_spill == False` in every GPU run (max `26.0 MiB` shared vs `128.0 MiB` spill gate).
- Audible TTFA improved from `407.25–494.58 ms` (stock) to **`290.52–324.02 ms`** on V1.5 (`~313–324 ms` steered; `v15_wave3_gate.json` confirms `edge_ttfa_raw_p50_ms <= 160 ms`, `edge_rtf_p50 <= 0.30`, `edge_peak_rss_mib <= 900 MiB` all PASS across `s1/s2/s3`).
- `v15_steer_s3` failed the `edge_vram` gate (`582.1 MiB` vs `< 500.0 MiB` threshold in `benchmarks/results/v15_wave3_gate.json`).

### 1.2 Per-Bucket Latency Profile (`benchmarks/results/wave35_vram_ab.json`)

| Bucket | n | Reuse ON (`0`) TTFA raw p50 / Playable 120 ms / RTF p50 | Reuse OFF (`1`) TTFA raw p50 / Playable 120 ms / RTF p50 |
|---|---:|---:|---:|
| `neutral` | 6 | 162.53 ms / 270.51 ms / 0.294× | 143.48 ms / 250.06 ms / 0.262× |
| `expressive` | 12 | 161.75 ms / 257.64 ms / 0.272× | 162.69 ms / 257.68 ms / 0.247× |
| `adversarial` | 6 | 176.70 ms / 280.66 ms / 0.259× | 155.72 ms / 242.67 ms / 0.249× |
| `short_ack` | 12 | 111.55 ms / 225.77 ms / 0.421× | 120.17 ms / 219.27 ms / 0.396× |
| **Overall aggregate (`103.79 s` audio)** | 36 | `gen=29.44 s`, **0.284×** (`p50=0.29×`) | `gen=27.50 s`, **0.265×** (`p50=0.26×`) |

`short_ack` clips (`0.87–1.47 s`) show higher RTF (`0.40–0.42×`) purely from fixed per-request prefill + HTTP/ramp overhead (~`350–490 ms` total wall time), while raw TTFA is lowest (`111.55–120.17 ms`).

### 1.3 Host RSS & Commit Memory Breakdown

| Component | Measured Size | Source / Behavior |
|---|---:|---|
| Steady `zonos3-server.exe` RSS (`p50`–peak) | `781.3–863.8 MiB` | `wave35_vram_ab.json` (`781.3–802.6 MiB`), `v15_wave3_gate.json` (`832.7–863.8 MiB`). |
| Cold-start `VOICEAI_REPACK_SAVE=1` RSS spike | **`1,027.7 MiB`** | `wave3_dose_sanity.json` (`vram_monitor.peak_rss_mb=1027.7`) vs steady dose arms (`781.1–783.5 MiB`). Triggered by `benchmarks/bench_eval_v1.py:336-341` when `v15-q4_0-exp-q8_0-mix.experts.bin` (`424.7 MB`) does not exist yet and `repack_save()` (`changes.patch` / `zonos3.cpp`) builds and writes it in RAM. |
| Private commit (`private_mib`) in `wave35_vram_ab.json` | `680.0 → 1,242.8 MiB` (ON)<br>`681.6 → 1,250.8 MiB` (OFF) | Tracks WDDM `DedicatedUsage` closely (`+562.8` / `+569.2 MiB` commit rise vs `+427.7 MiB` WDDM rise) because `ggml-vulkan` maps `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` buffers into host address space (`ggml-vulkan-buffers.cpp:188-190, 237-244`). |
| KV cache (`VOICEAI_ZONOS3_SHORT_KV=1`) | `768` rows (no fallback) | Confirmed `kv_receipt.effective_rows=768`, `fallback_count=0`, `no_4608_fallback=True` across `wave3_dose_sanity.json` and both arms of `wave35_vram_ab.json`. |
| Earlier `zonos3-lean` baseline (`check-plain.txt`) | `commit 493 → 827 MiB`, `GPU 203 → 357 MiB` | `data/voice_lab/diagnostics/efficiency-20261224T230607Z/voice-server/check-plain.txt` over 14 varied replies (stock `ref`: `commit 1017 → 2023 MiB`, `GPU 216 → 313 MiB`). |

### 1.4 WDDM VRAM Budget Breakdown

| State | Dedicated VRAM (MiB) | Shared VRAM (MiB) | Evidence |
|---|---:|---:|---|
| ZAC weights (`zac-keep2-q5_k.gguf` `139.7 MiB` on disk) + KV + warmed ramp graphs | `220.4–227.2 MiB` | `16.0–18.0 MiB` | `wave3_dose_sanity.json` (`220.4 MiB`), `wave35_vram_ab.json` clip #1 `savannah_01` (`227.2 MiB`). |
| Prior unsteered/steered `eval_v1` peaks | `357.4–593.4 MiB` | `26.0 MiB` | `s2=357.4`, `tagdec_sw36=371.4` (`wave35` ref notes prior `593.0`), `s1=479.0`, `s3=582.1`, `extra_delta=593.4`. |
| `wave35_vram_ab.json` per-clip plateau (both arms) | `654.9 MiB` | `26.0 MiB` | Flat across the last 23/36 clips in both `reuse_on` and `reuse_off`. |
| `wave35_vram_ab.json` monitor peak (both arms) | **`672.8 MiB`** | `26.0 MiB` | `+17.9 MiB` above per-clip post-clip sample; `nvidia-smi` delta `+758 MiB` (`reuse_on`, `846 → 1604`) / `+683 MiB` (`reuse_off`, `928 → 1611`). |

---

## 2. Definitive Root Cause & Patch Spec for the `672.8 MiB` WDDM Graph-Cache Growth

### 2.1 Clip-by-Clip Forensic Trace (`benchmarks/results/wave35_vram_ab.json`)

| # | Clip | Frames (`audio_s × 15`) | `NO_STREAM_REUSE=0` Ded. (Δ) / Priv. (Δ) | `NO_STREAM_REUSE=1` Ded. (Δ) / Priv. (Δ) |
|---:|---|---:|---:|---:|
| 1 | `savannah_01` | 46 | 227.2 (+0.0) / 680.0 (+0.0) | 227.2 (+0.0) / 681.6 (+0.0) |
| 2 | `savannah_06` | 65 | 233.1 (+5.9) / 689.3 (+9.3) | 233.1 (+5.9) / 688.3 (+6.7) |
| 4 | `savannah_11` | 48 | 240.2 (+7.1) / 690.7 (+6.7) | 236.2 (+3.1) / 694.7 (+3.2) |
| 5 | `savannah_15` | 14 | 246.1 (+5.9) / 719.2 (+28.5) | 242.0 (+5.8) / 705.9 (+11.2) |
| 7 | `imogen_01` | 54 | **620.9 (+374.8)** / **1,148.7 (+411.0)** | 253.4 (+11.4) / 718.6 (+12.6) |
| 8 | `imogen_05` | 57 | 632.3 (+11.4) / 1,179.5 (+30.8) | 264.7 (+11.3) / 734.8 (+16.2) |
| 9 | `imogen_09` | 57 | 632.3 (+0.0) / 1,182.7 (+3.2) | **396.6 (+131.9)** / 748.3 (+13.5) |
| 10 | `imogen_11` | 59 | 643.6 (+11.3) / 1,200.3 (+17.6) | 407.9 (+11.3) / **898.2 (+149.9)** |
| 12 | `imogen_16` | 15 | 643.6 (+0.0) / 1,208.7 (+17.7) | **643.6 (+235.7)** / 917.3 (+19.1) |
| 13 | `jett_01` | 41 | **654.9 (+11.3)** / 1,231.5 (+22.8) | **654.9 (+11.3)** / **1,177.4 (+260.1)** |
| 14–36 | `jett_06`..`rupert_16` | 13–77 | **654.9 (flat)** / ~1,208–1,243 | **654.9 (flat)** / ~1,204–1,251 |

*(Note: `res.private_mib` in `benchmarks/bench_eval_v1.py:579` is sampled after the HTTP stream ends; `wddm_dedicated_mib` in `benchmarks/run_wave35_vram_ab.py:168-174` is sampled right after `adapter.synthesize()`, and the 1–2 clip lag in `priv` on `reuse_off` reflects WDDM/OS working-set accounting latency vs `Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory`.)*

### 2.2 Three Proven Mechanisms in Source (`changes.patch` + `zac.cpp` + `ggml-vulkan`)

1. **Defect #1 — Unbounded process-global `partial_graphs` cache (`changes.patch:941, 968-972, 1302-1310`):**
   - `changes.patch:941` declares a global static map across all `zac_model` instances:
     ```cpp
     static std::map<std::tuple<const zac_model *, int, int, std::vector<bool>>, std::shared_ptr<zac_model::zac_graph>> partial_graphs;
     ```
   - `changes.patch:1302-1310` caches every `(m, gf, n_valid, cb_missing)` with `n_valid <= 2` (`cb_missing` is a 10-element `std::vector<bool>`).
   - `changes.patch:968-972` (`drop_spares(m)`) is called **only** inside `zac_free(m)` (`changes.patch:375`) — **never** in `zac_stream_flush`, with **zero** entry cap and **zero** LRU eviction.
   - Each cached entry owns a `4 MiB` metadata `ggml_context` (`changes.patch:1170`, down from `64 MiB` upstream `zac.cpp:1114`) **and** its own `ggml_gallocr_t` (`zac.cpp:1186-1187` / `build/zonos3-vulkan/servers/ggml/src/zac.cpp:1195-1196`).

2. **Defect #2 — Why `VOICEAI_NO_STREAM_REUSE=1` showed `0.0 MiB` VRAM difference (`changes.patch:1299-1310, 1495-1500`):**
   - **Both** `m.graphs` cleanup guards are gated on `stream_reuse()` (`!getenv("VOICEAI_NO_STREAM_REUSE")`):
     - Stale `kv_id` sweep in `decode_chunk` (`changes.patch:1299-1301`):
       ```cpp
       if (m.is_gpu && stream_reuse()) {   // graphs of an earlier stream can never be used again: release them now
           for (auto it = m.graphs.begin(); it != m.graphs.end();) it = it->second && it->second->kv_id != st.kv_id ? m.graphs.erase(it) : std::next(it);
       }
       ```
     - Non-ramp tail prune in `zac_stream_flush` (`changes.patch:1495-1500`):
       ```cpp
       if (m.is_gpu && stream_reuse()) {   // keep the streaming ramp's shapes; a clause's odd-sized tail rarely repeats
           for (auto it = m.graphs.begin(); it != m.graphs.end();) {
               const int n = it->first.second;
               it = n == 1 || n == 2 || n == 4 || n == 8 || n == 15 ? std::next(it) : m.graphs.erase(it);
           }
       }
       ```
   - Meanwhile, `m.graphs[{gf, n_valid}]` caching itself stays **always enabled** for `!partial` (`changes.patch:1302`: `if (m.is_gpu && (!partial || (stream_reuse() && n_valid <= 2)))`).
   - Result: when `VOICEAI_NO_STREAM_REUSE=1`, `take_spare`/`give_spare` are skipped so every request creates a brand-new `st.kv_id` (`zac.cpp:962`), `partial_graphs` is bypassed, **but every single odd-tail `{gf, n_valid}` graph ever seen (`1..32`) remains pinned in `m.graphs` indefinitely** (until that exact `{gf, n_valid}` repeats and hits `slot.reset()`). Up to 32 simultaneous `ggml_gallocr_t` buffers stay resident — completely canceling out any savings from disabling `partial_graphs`!

3. **Defect #3 — Unpooled per-graph Vulkan `vkAllocateMemory` + Observed `+374.8 MiB` Cliff (`ggml-vulkan-buffers.cpp:155, 218-246`, `ggml-vulkan.cpp:13133`, `ggml-alloc.c:939`):**
   - `ggml_backend_vk_buffer_type_alloc_buffer` (`ggml-vulkan.cpp:13127-13140`) delegates directly to `ggml_vk_create_buffer_device` (`ggml-vulkan-buffers.cpp:218-246`), which performs a **standalone `device->device.allocateMemory(...)` call** (`ggml-vulkan-buffers.cpp:155`) for **every** `ggml_gallocr_t` compute buffer (`ggml-alloc.c:939`). There is **no Vulkan suballocator/slab pool** in `ggml-vulkan-buffers.cpp` — `suballocation_block_size` (`ggml-vulkan.cpp:4213-4221`) is only a max single-buffer cap (`1 GiB`).
   - On discrete GPUs (`!device->uma`), `ggml_vk_create_buffer_device` prefers `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (`ggml-vulkan-buffers.cpp:237-244`), mapping buffers directly into host memory (`ggml-vulkan-buffers.cpp:188-190`). That explains why `private_mib` tracks `wddm_dedicated_mib` jump-for-jump.
   - **Small step deltas (`+3.1`, `+5.8`, `+5.9`, `+7.1`, `+11.3`, `+11.4 MiB`)** match individual newly materialized `zac_graph` Vulkan compute buffers (`gf=4` vs `gf=8/16`).
   - **Honest gap — the `+374.8 MiB` (`reuse_on`, `imogen_01`) / `+131.9` + `+235.7 MiB` (`reuse_off`, `imogen_09` & `imogen_16`) cliff:** In `reuse_on`, `m.graphs` should retain only the 5 ramp shapes (`{4,1}, {4,2}, {4,4}, {8,8}, {16,15}`) after `zac_stream_flush` (`changes.patch:1495-1500`), and `partial_graphs` only caches `n_valid <= 2` shapes. Yet **both** `reuse_on` and `reuse_off` jumped by `~375 MiB` (and `private_mib` jumped `~410 MiB`) and converged to the **exact same `654.9 MiB` per-clip / `672.8 MiB` monitor plateau**, even though `wave3_dose_sanity.json` (65 clips, zero `short_ack`, 28 distinct frame counts) stayed at `220.4 MiB`!
   - **What is proven vs what is still hypothesis:**
     - *Proven:* `partial_graphs` is unbounded and never flushed; `NO_STREAM_REUSE=1` disables both `m.graphs` sweep/prune guards while keeping `m.graphs` insertion active; `ggml-vulkan` performs raw unpooled `vkAllocateMemory` per `ggml_gallocr_t`; `nvidia-smi` confirms the `+683–758 MiB` delta is real device memory, not a WDDM counter artifact.
     - *Hypothesis requiring `GGML_VK_MEMORY_LOGGER=1` (1-minute trace, `ggml-vulkan-types.h:1142, 1165-1178`):* Whether the `~375 MiB` jump comes from (a) `vk_device` ReBAR/WDDM VidMm heap slab growth after exhausting initial `DEVICE_LOCAL|HOST_VISIBLE` pages (`~256 MiB` BAR1), (b) `zac_graph` allocations leaking via a `prealloc_x`/`prealloc_y` high-water mark (`ggml-vulkan.cpp:12233-12266`) or deferred `vk_buffer` lifetime, or (c) `gf=32` / `partial_graphs` peak overlap inside `decode_chunk` (`changes.patch:1309` allocates `build_decode_graph` *before* releasing stale graphs in `reuse_off`, and `zac_stream_decode` runs `gf=32` inside `decode_chunk`).

### 2.3 Bounded-LRU / Cap Patch Spec (`zac.h` + `zac.cpp` + `scheduler.cpp`)

**Target files:** `E:\C-overflow\voiceai-bench\build\zonos3-vulkan\servers\ggml\src\zac.h` & `zac.cpp` (mirrored in `changes.patch`; upstream PR candidate for `Zyphra/ZONOS3`).

1. **Always sweep stale `kv_id` entries & bound `m.graphs` (removes `stream_reuse()` gating bug):**
   - Replace `changes.patch:1299-1301`:
     ```cpp
     // Release stale-stream graphs regardless of VOICEAI_NO_STREAM_REUSE.
     if (m.is_gpu) {
         for (auto it = m.graphs.begin(); it != m.graphs.end();)
             it = (it->second && it->second->kv_id != st.kv_id) ? m.graphs.erase(it) : std::next(it);
     }
     ```
   - In `zac_stream_flush` (`changes.patch:1495-1500`), remove the `stream_reuse()` gate and keep **only** the 5 ramp shapes (`{4,1}, {4,2}, {4,4}, {8,8}, {16,15}`):
     ```cpp
     if (m.is_gpu) {
         for (auto it = m.graphs.begin(); it != m.graphs.end();) {
             const int n = it->first.second;
             const bool keep = stream_reuse() && (n == 1 || n == 2 || n == 4 || n == 8 || n == 15);
             it = keep ? std::next(it) : m.graphs.erase(it);
         }
     }
     ```

2. **Add an LRU cap (`kMaxPartialGraphs = 4`, `kMaxCompleteGraphs = 6`, configurable via `VOICEAI_ZAC_GRAPH_CAP`) + single shared `ggml_gallocr_t`:**
   - Replace the global `std::map` (`partial_graphs` at `changes.patch:941`) and `m.graphs` (`zac.h:44`) with a per-`zac_model` LRU struct (`std::list` + `std::unordered_map` or `std::map` + monotonic `uint64_t last_use`):
     - `partial_graphs`: move from static global into `zac_model` (eliminates cross-model mutex contention and leak risk), cap at **4 entries** (covers the 1–2 common `stream_codebooks=1, scope="first"` shapes).
     - `m.graphs`: cap at **6 entries** (5 ramp shapes + 1 transient tail). On eviction, `slot.reset()` runs **before** calling `build_decode_graph(...)` so old and new `VkDeviceMemory` never overlap.
     - Add `zac_release_graphs(m)` helper called from `zac_free(m)` and optionally after N idle seconds.
   - **Shared `ggml_gallocr_t` compute arena (biggest VRAM win):**
     - Currently every `zac_graph` creates its own `g->alloc = ggml_gallocr_new(m.buft)` (`zac.cpp:1186-1187`).
     - Wait: `ggml_gallocr_alloc_graph` (`ggml-alloc.c:1052-1065`) only needs a single `m.galloc` per `zac_model` lane (each `zac_model` is already single-threaded per `zac.h:42`!). Wait — because `build_decode_graph` runs once and `g->alloc` buffers are only needed *during* `ggml_backend_graph_compute` (`zac.cpp:1357-1358`), sharing **one** `ggml_gallocr_t` per lane (reserved once for worst-case `gf=32` during warmup in `scheduler.cpp:88-102`) eliminates **every** per-shape `vkAllocateMemory` churn.
     - *Alternative zero-rebuild diagnostic:* Test `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (mapped to `device->disable_host_visible_vidmem`, `ggml-vulkan-buffers.cpp:229`) alongside `GGML_VK_MEMORY_LOGGER=1` to confirm whether ReBAR `DEVICE_LOCAL|HOST_VISIBLE` exhaustion triggers the `+374.8 MiB` cliff.

3. **Expected Impact & Risk:**

| Change | Expected Dedicated VRAM Savings | Expected Private Commit Savings | TTFA Risk | Effort |
|---|---:|---:|---|---|
| Remove `stream_reuse()` gate on `m.graphs` sweep/flush | `~100–250 MiB` (when `NO_STREAM_REUSE=1`) | `~100–250 MiB` | None (tail shapes rarely repeat) | S (~10 LoC) |
| Bound `partial_graphs` (LRU cap `4`) + `m.graphs` (LRU cap `6`) | `~30–120 MiB` (caps worst-case unbounded growth) | `~30–120 MiB` | `< 1–3 ms` on rare cache miss | S (~60 LoC) |
| Shared single `ggml_gallocr_t` per lane (reserved for `gf=32`) | **`~200–400 MiB`** (collapses `672.8 → ~260–340 MiB` target) | **`~300–500 MiB`** | `0 ms` warm (no per-shape realloc); verify bit-exactness across widths | M (~80 LoC) |

*Note on `ggml_vk_memory_logger`*: Rebuild is **not** required to check whether `~375 MiB` is `vkAllocateMemory` inside `ggml-vulkan` — check if `GGML_VK_MEMORY_LOGGER` is compiled in (`ggml-vulkan-types.h:1142`) first.

---

## 3. Production Drop-In Integration Blueprint for `VoiceAIDecison`

All changes below are **minimal, targeted, backward-compatible** proposals for `src/voiceai/tts/zonos_server.py` and `src/voiceai/tts/zonos3.py` (no files were edited during this audit).

### 3.1 `src/voiceai/tts/zonos_server.py` Minimal Diff Plan

| Anchor | Current Code | Proposed Change |
|---|---|---|
| Lines 48–50 | `_WEIGHTS_SHA256 = "39c3f79b..."`, `_MODEL_SAMPLE = "e43a551c..."`, `_BACKBONE_THREADS = 3` | Add V1.5 constants with fallback to stock `gguf_jarvis` when absent:<br>• `_V15_DIR = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill"`<br>• `_V15_MODEL = _V15_DIR / "v15-q4_0-exp-q8_0-mix.gguf"`<br>• `_V15_SAMPLE = "2079e1b016099eda744bdab6249b67efec5ed8f5686c5908434ebf83e3ed3fcb"`<br>• `_V15_WEIGHTS = _V15_DIR / "v15-q4_0-exp-q8_0-mix.experts.bin"`<br>• `_V15_WEIGHTS_SHA256 = "e253b67323ca3052b431e33e61f5057339c75937231699222c12c863b70ebfa7"`<br>• `_V15_STEER = _V15_DIR / "steer_v15.gguf"`<br>• `_V15_STEER_SHA256 = "432b180591463d15586f2c4151971a5d6b984f477e47f6e5c0f152175be0043b"` |
| `_bundle()` (lines 53–57) | Hardcodes `backbone-ptq.gguf` + `steer.gguf`. | When `not reference` and `_V15_MODEL.is_file()` and `_verified(_sample, _V15_SAMPLE, _V15_MODEL)`, select `_V15_MODEL`; if `_V15_STEER.is_file()` and `_verified(_sha256, _V15_STEER_SHA256, _V15_STEER)`, select `_V15_STEER`, else fall back cleanly to `folder / "steer.gguf"` (or omit `--steer` with a warning if neither exists). |
| `_app_build()` (lines 95–111) | Only checks `_WEIGHTS_SHA256` / `_MODEL_SAMPLE` for `experts.bin`. | Match `(model, sample_hash, weights_path, weights_sha256)` pair for either V1.5 or stock so `VOICEAI_REPACK_FILE` + `VOICEAI_REPACK_PREFETCH=1` activates for V1.5 (preventing the `1,027.7 MiB` cold-start `VOICEAI_REPACK_SAVE=1` spike in production!). |
| `ensure_ready()` (lines 281–312) | Sets `env.update({"ZAC_THREADS": str(self._threads), "ZONOS3_SILENCE_PREFILL_FRAMES": "1", ...})` and passes `--batch 1 --zac-threads 1`. | 1. Change `ZONOS3_SILENCE_PREFILL_FRAMES` default to `"3"` (matches V1.5 eval config).<br>2. **Thread pinning fix:** Align `ZAC_THREADS` (`bench_eval_v1.py:333` uses `ZAC_THREADS="6"`, `VOICEAI_THREADS="3"`, `--zac-threads 1`; currently `zonos_server.py:303` passes `ZAC_THREADS=str(self._threads)` which is `2` in `quiet` or `6` in `interactive`/`background` — keep `ZAC_THREADS="6"` on CPU ZAC fallback and `VOICEAI_THREADS="3"` on backbone).<br>3. When `pilot` is False and `self._compact` is True, keep `VOICEAI_ZONOS3_SHORT_KV=1`, `VOICEAI_ZONOS3_LAZY_ROWS=1`, `--batch 1`, `--max 450`, `--stream-decode-default prefix`, and confirm `kv_receipt.effective_rows == 768` in startup logs. |
| `stop()` (lines 329–343) | `terminate()` + `wait(timeout=5)`. | Add `child.kill()` fallback on `subprocess.TimeoutExpired` so a hung Vulkan/HTTP shutdown can never leak a stray `zonos3-server.exe`. |

**Critical `repack` Prewarm / Cold-Start Rule:**
- Never pass `VOICEAI_REPACK_SAVE=1` in the live app launcher. Build `v15-q4_0-exp-q8_0-mix.experts.bin` (`424.7 MB`) **once offline** during model install/setup, verify its SHA-256, and run production strictly read-only with `VOICEAI_REPACK_FILE` + `VOICEAI_REPACK_PREFETCH=1`. This eliminates the **`+244 MiB` RSS spike** (`1,027.7` vs `783.5 MiB` in `wave3_dose_sanity.json`).

### 3.2 `src/voiceai/tts/zonos3.py` Minimal Diff Plan

| Anchor | Current Code | Proposed Change |
|---|---|---|
| `__init__()` (lines 136–146) | `silence_prefill_frames: int | None = 1`, `temperature: float | None = 0.0` | Set V1.5 defaults (configurable via `TTSConfig` or constructor kwargs): `silence_prefill_frames=3`, `temperature=0.25`, `compressor_mode: str = "relaxed"`. **Preserve `temperature=0.0` when falling back to stock `backbone-ptq.gguf`** (stock quantized checkpoint needed greedy decoding for `short_ack` EOS stability per comment at lines 140–143). |
| `_compressor()` (lines 421–426) | Uses `silence_db=-51, target_gap_ms=240` only for `_use_studio_delivery()` + `_INTERNAL_STOP`; else `kokoro.py:91-92` defaults (`-45.0 dBFS`, `180.0 ms`). | When `compressor_mode == "relaxed"` (V1.5 default), return `_RequestAudio(_StreamingDeadAirCompressor(rate, silence_db=-58.0, target_gap_ms=500.0))` matching `benchmarks/bench_eval_v1.py:86`. |
| `_load_controls()` (lines 336–352) | Detects `bundle == "studio_mect60k_x10"`. | Detect V1.5 steering bundle (`{"delivery.whisper", "delivery.irony_warm", "delivery.paralinguistic", "delivery.urgent_shout", "expressive.61b_acting"} <= set(self._control_spaces or ())`). Load optional `steer_v15_wave3_cal.json` if `/v2/controls` lacks `calibration.by_speaker`. |
| `_build_v2_payload()` (lines 518–575) | Does not invoke `tag_steer_adapter` or pass `steer_hold` / `steer_onset_seconds` / `steer_ramp_seconds`. | When V1.5 controls are loaded and `speaker_mode == "embedding"`: call `build_tag_steering(clean_text, speaker=self.voice, speaker_mode=payload.get("speaker_mode", "embedding"), calibration=cal, available_controls=self._control_spaces, controls_cfg_scale=1.0, enable_urgent_shout=False, steer_exclamations=False)`. **Graceful fallback:** if `steer_v15.gguf` is absent (`self._control_spaces` empty or missing V1.5 IDs), emit zero steering fields and preserve `clean_text` synthesis unchanged. Note `generate.cpp:431, 439` rule: **never** send `controls_cfg_scale != 1.0` with `--batch 1` (`generate.cpp:440` returns HTTP 400). |
| Barge-in cancellation (`stream_synthesize()`, lines 632–685) | `async with client.stream(...) as r:` closes the socket when `asyncio.CancelledError` propagates from `pipeline.py:717`. | Already aligns with server-side drop handling (`generate.cpp:492-502` sets `job->client_dropped = true` on write failure / response close, and `scheduler.cpp:454-456` evicts the slot next tick). **Hardening:** wrap `r.aiter_bytes()` cleanly (no buffering beyond the 4-byte float32 sample alignment) and ensure `pipeline.py` cancels the task immediately before waiting for `finish()`, keeping barge-in latency `< 5 ms`. Consider setting `httpx.Limits(max_keepalive_connections=1)` for `--batch 1` to avoid holding idle sockets during disconnects. |

*(Note: verify `bench_eval_v1.py:553` reads `"X-Sample-Rate"` while `generate.cpp:477` sends `"X-Audio-Sample-Rate"` — `src/voiceai/tts/zonos3.py:665` already uses the correct header `"X-Audio-Sample-Rate"`.)*

### 3.3 Exact Regex Fix for IPv6 `[2001:0db8:...]` & Non-Tag Bracket Literals

In `benchmarks/tag_steer_adapter.py:16`, `_TAG_RE = re.compile(r"\[([^\]]+)\]")` matches **any** bracketed substring — including IPv6 literals inside URLs (`em_101`: `https://<user>:<redacted>@[2001:0db8:85a3::8a2e:0370:7334]:8443/reports/...`), causing `1/180` false positive on EmergentTTS (classified via fallback `return "expressive.61b_acting"` at `tag_steer_adapter.py:51`).

**Drop-in replacement (preserves exact character offsets for `control_spans`):**
```python
_URL_RE = re.compile(r"https?://\S+", re.I)
_TAG_RE = re.compile(r"(?<![@:/\w])\[([A-Za-z][A-Za-z0-9 ,'\-/]{0,63})\](?!\s*[:/])")

def _iter_tag_matches(text: str):
    # Blank out URL spans with equal-length spaces so m.start()/m.end() remain valid for control_spans.
    masked = _URL_RE.sub(lambda m: " " * len(m.group(0)), text)
    for m in _TAG_RE.finditer(masked):
        inner = m.group(1)
        if not _PAUSE_RE.match(inner):
            yield m
```
Additionally, for production `zonos3.py`, prefer matching `inner` against an **explicit known-cue keyword match** (rather than falling through to `expressive.61b_acting` on arbitrary words) so literal prose brackets like `[TODO]`, `[see page 3]`, or `[a, b, c]` never trigger unintended steering.

**Verified dry-run result (executed read-only during this audit):**
- **EmergentTTS 180 prompts:** **`0/180` hits** (`em_101` eliminated, `0/180` bare-`!` steers preserved).
- **Unit cases:** `14/14` PASS (`[whisper]`, `[measured dry irony]`, `[tired exhale]`, `[sigh]...[chuckle]`, `[firm urgent shout]`, `[pause: 0.5s]`, IPv6 URL, `[::1]:8080`, `items[0]`, `config[env]`, `[1]`, `[2026-12-27]`, bare `!`).

### 3.4 Operational Note on `VOICEAI_ZONOS3_SHORT_KV=1` & `controls_cfg_scale`
- `src/voiceai/tts/zonos_server.py:274-276` currently **requires** `VOICEAI_ZONOS3_BIN` and `VOICEAI_ZONOS3_BIN_SHA256` whenever `VOICEAI_ZONOS3_SHORT_KV=1` is set in the parent environment; otherwise it raises `RuntimeError`. In the default `_app_build()` branch (line 281), `env` inherits `_PILOT: "1"` automatically **without** needing the external env vars. Keep using `_app_build()` for production so `VOICEAI_ZONOS3_SHORT_KV=1` works seamlessly out of the box.
- Because production runs `--batch 1`, `controls_cfg_scale` and `speaker_cfg_scale` **must** remain `1.0` (omitted from payload); `generate.cpp:432, 440` hard-rejects CFG with HTTP 400 when `batch_slots < 2`.

---

## 4. Prioritized Engineering Roadmap

| Priority | Item | Est. Latency / Memory Win | Effort | Risk | Verification Command |
|---|---|---|---|---|---|
| **P0** | Harden `tag_steer_adapter.py` regex against IPv6/URLs/literals + disable catch-all unknown-bracket fallback in prod | `0 ms`, eliminates `1/180` false steer on URLs & prose brackets | XS (15 min) | Low | `uv run python benchmarks/tag_steer_adapter.py` + EmergentTTS 180-prompt dry-run |
| **P0** | Wire `v15-q4_0-exp-q8_0-mix.gguf` + `steer_v15.gguf` + `steer_v15_wave3_cal.json` + `compressor="relaxed"` + `silence_prefill_frames=3` + `T=0.25` into `zonos_server.py` / `zonos3.py` with stock fallback | Audible TTFA **`407 → ~313–324 ms`**, RTF **`0.28 → 0.22–0.26×`**, `0` stalls | S (1–2 hr) | Low (fallback preserved) | `uv run pytest tests/test_eval_v1.py tests/test_distill_pipeline.py -v` + unit test for missing `steer_v15.gguf` fallback |
| **P0** | Pre-build `v15-q4_0-exp-q8_0-mix.experts.bin` offline; enforce read-only `VOICEAI_REPACK_PREFETCH=1` + SHA-256 check in `zonos_server.py`; add `child.kill()` timeout fallback in `stop()` | **`-244 MiB`** startup RSS spike (`1,027.7 → ~783 MiB`) | S (30 min) | Very Low | Launch `LocalZonosServer` check verifying `peak_rss_mb < 850 MiB` and `0` stray processes |
| **P0** | Run 1-shot diagnostic with `GGML_VK_MEMORY_LOGGER=1` + `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` on `wave35` sweep36 | Attributes the `+374.8 MiB` cliff definitively (ReBAR vs `m.graphs` vs `prealloc`) | XS (15 min) | None (read-only diag) | `uv run python benchmarks/run_wave35_vram_ab.py --mode c1` |
| **P1** | Patch `zac.cpp` / `changes.patch`: remove `stream_reuse()` gate on stale-`kv_id` sweep & flush-prune; move `partial_graphs` into `zac_model` with LRU cap `4`; LRU-cap `m.graphs` at `6` | **`-100 to -250 MiB`** VRAM (`NO_STREAM_REUSE=1`), **`-30 to -120 MiB`** worst-case unbounded growth | S–M (2–4 hr) | Low | Rebuild `zonos3-lean`, re-run `run_wave35_vram_ab.py --mode c1`, confirm bit-identical PCM & `ded < 400 MiB` |
| **P1** | Share a single `ggml_gallocr_t` per ZAC lane (reserved at warmup for `gf=32`) | **`-200 to -400 MiB`** dedicated VRAM (`672.8 → ~260–340 MiB`), **`-300 to -500 MiB`** private commit | M (1 day) | Medium (verify precision across widths) | Bit-exact / SNR check on 32 clips + `run_wave35_vram_ab.py --mode c1` + 120-clip `eval_v1` `s3` |
| **P2** | Add idle-time `zac_release_graphs()` hook + `httpx` disconnect hardening (`max_keepalive_connections=1`) | Reclaims graph buffers during long pauses; cleaner barge-in socket teardown | S (1–2 hr) | Low | Simulated 5-min conversation soak with barge-in interrupts |
| **P2** | Fix `benchmarks/bench_eval_v1.py:553` header name (`"X-Sample-Rate"` → `"X-Audio-Sample-Rate"`) and align `ZAC_THREADS` env between `zonos_server.py:303` and `bench_eval_v1.py:333` | Benchmark/prod parity | XS (15 min) | None | `uv run pytest tests/test_eval_v1.py -v` |
| **P2** | File upstream PR/issue to `Zyphra/ZONOS3` with bounded-LRU `m.graphs` / `partial_graphs` finding + `zonos3-steer.cpp` / `convert_gguf.py` notes | Upstream maintenance benefit | S | None | Manual review before posting |

---

## 5. Key Cited Files & Exact Evidence Paths

- `src/voiceai/tts/zonos3.py` (lines 136–146, 336–352, 421–426, 518–575, 632–685)
- `src/voiceai/tts/zonos_server.py` (lines 42, 48–57, 95–111, 274–312, 329–343)
- `src/voiceai/tts/base.py` (lines 12–50)
- `src/voiceai/tts/kokoro.py` (lines 84–99)
- `src/voiceai/pipeline.py` (lines 284–301, 576, 707–726)
- `benchmarks/tag_steer_adapter.py` (lines 16–51, 88–143)
- `benchmarks/bench_eval_v1.py` (lines 86, 293–341, 553, 579)
- `benchmarks/run_wave35_vram_ab.py` (lines 168–174)
- `benchmarks/results/wave35_vram_ab.json`, `benchmarks/results/v15_wave3_gate.json`, `benchmarks/results/wave3_dose_sanity.json`, `benchmarks/results/steer_v15_wave3_cal.json`, `benchmarks/results/wave35_adapter_verify.json`
- `E:\C-overflow\voiceai-bench\bin\zonos3-lean\changes.patch` (lines 375, 936–972, 1170, 1296–1315, 1492–1500)
- `E:\C-overflow\zonos3-mini\servers\ggml\src\zac.h` (lines 42–46), `zac.cpp` (lines 923–962, 1110–1187, 1243–1255), `server/generate.cpp` (lines 431–441, 477, 492–502), `server/scheduler.cpp` (lines 88–102, 454–456), `zonos3-steer.cpp`
- `E:\C-overflow\voiceai-bench\build\zonos3-vulkan\servers\ggml\ggml\src\ggml-alloc.c` (lines 915–939, 1052–1065)
- `E:\C-overflow\voiceai-bench\build\zonos3-vulkan\servers\ggml\ggml\src\ggml-vulkan\ggml-vulkan.cpp` (lines 4213–4221, 12233–12266, 13127–13140)
- `E:\C-overflow\voiceai-bench\build\zonos3-vulkan\servers\ggml\ggml\src\ggml-vulkan\ggml-vulkan-buffers.cpp` (lines 155, 188–190, 218–246)
- `E:\C-overflow\voiceai-bench\build\zonos3-vulkan\servers\ggml\ggml\src\ggml-vulkan\ggml-vulkan-types.h` (lines 1045–1055, 1142, 1165–1178)
