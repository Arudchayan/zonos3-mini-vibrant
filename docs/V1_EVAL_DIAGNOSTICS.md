# V1 Unconfounded Evaluation, UTMOSv2 & OOD Diagnostics

- **Generated (UTC):** `2026-12-27T09:20:15Z`
- **ASR (matched across ALL runs):** `faster-whisper large-v3-turbo (fp16 CUDA)` + local CPU Parakeet-TDT-v2
- **Perceptual MOS:** `utmos22_strong` (note: `utmosv2: FileNotFoundError: [Errno 2] No such file or directory: 'wget'`)
- **Modal L4 Scoring Time / Est. Cost:** `276.5 s` (`$0.0615`)
- **Local Synthesis Flags (all Mini runs):** `--gpu-decoder --compressor relaxed --temperature 0.25 --silence-prefill 3`, no `--steer`, per-clip frozen `seed`, `plain` for stock / `inline` for distilled, warm pre-repack.

## 1. Frozen `eval-v1` (120 clips, 6 voices; `sw36` = 36 clips)

| Run | OK | Empty | Babble | WER (Turbo/OK) | WER Parakeet | Tag Leak | Literal | WeSpk | MOS | RTF p50 | TTFA raw/aud | Host CPU | RSS / WDDM ded |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---|---:|---|
| `v1_teacher_61b_ceiling` | 120/120 | 0 | 3 | 0.0614/0.0614 | 0.0664 | 0 | 18/18 | 0.8150 | 3.9650 | n/a | n/a | n/a | n/a |
| `v1_base_stock_p3` | 118/120 | 2 | 4 | 0.0498/0.0394 | 0.0523 | 0 | 17/17 | 0.7416 | 4.2082 | 0.25x | 138/388 ms | 91% | 856 / 371 MiB |
| `v1_s1b_inline_sw36` | 36/36 | 0 | 8 | 0.0532/0.0532 | 0.0780 | 0 | n/a | 0.7718 | 4.0011 | 0.31x | 146/380 ms | 100% | 740 / 214 MiB |
| `v1_s2a_mix_p3` | 120/120 | 0 | 2 | 0.0398/0.0398 | 0.0357 | 0 | 18/18 | 0.8086 | 4.0743 | 0.26x | 140/337 ms | 90% | 859 / 374 MiB |
| `v1_s2b_mix_p3` | 120/120 | 0 | 4 | 0.0398/0.0398 | 0.0465 | 0 | 18/18 | 0.8093 | 4.0903 | 0.43x | 202/417 ms | 100% | 759 / 214 MiB |
| `v1_s2a_q8_p3` | 120/120 | 0 | 4 | 0.0473/0.0473 | 0.0423 | 0 | 17/18 | 0.8108 | 4.1121 | 0.42x | 190/388 ms | 100% | 1144 / 214 MiB |

## 2. Per-Bucket Whisper-Turbo WER (penalized) & Held-Out Custom Cues

| Run | Neutral | Expressive | Adversarial | Short Ack | Literal Neg | Custom 12 (WER / leak / MOS) |
|---|---|---|---|---|---|---|
| `v1_teacher_61b_ceiling` | 0.0277 | 0.0184 | 0.0642 | 0.8696 | 0.0053 | 0.0000 / 0 / 3.7136 |
| `v1_base_stock_p3` | 0.0277 | 0.0184 | 0.0792 | 0.2609 | 0.0585 | 0.0000 / 0 / 4.2461 |
| `v1_s1b_inline_sw36` | 0.0333 | 0.0000 | 0.0000 | 0.4333 | n/a | 0.0000 / 0 / 4.2095 |
| `v1_s2a_mix_p3` | 0.0277 | 0.0367 | 0.0755 | 0.1087 | 0.0000 | 0.0000 / 0 / 4.1032 |
| `v1_s2b_mix_p3` | 0.0277 | 0.0341 | 0.0604 | 0.2174 | 0.0000 | 0.0000 / 0 / 4.1512 |
| `v1_s2a_q8_p3` | 0.0277 | 0.0289 | 0.0679 | 0.2391 | 0.0426 | 0.0000 / 0 / 4.2213 |

## 3. `-23 LUFS` Loudness-Invariant Prosody (`expressive - neutral` delta)

| Run | F0 IQR Δ (st) | RMS DR Δ (dB) | Spectral Tilt Δ (dB) | Pause Ratio Δ | Breath Floor Δ | Gaps >180ms |
|---|---:|---:|---:|---:|---:|---:|
| `v1_teacher_61b_ceiling` | 0.2484 | 1.2129 | -2.6996 | 0.0817 | 0.0295 | 122 |
| `v1_base_stock_p3` | -0.2557 | -0.0135 | 1.4432 | 0.0315 | -0.0035 | 67 |
| `v1_s1b_inline_sw36` | -0.4779 | 0.2985 | 1.0816 | 0.0724 | 0.0022 | 36 |
| `v1_s2a_mix_p3` | -0.2915 | 0.7046 | -0.1464 | 0.0757 | 0.0161 | 112 |
| `v1_s2b_mix_p3` | 0.5305 | 0.7010 | -0.1631 | 0.0717 | 0.0127 | 113 |
| `v1_s2a_q8_p3` | -0.8604 | 0.1934 | -0.3460 | 0.0745 | 0.0085 | 116 |

## 4. OOD Unseen-Speaker Zero-Shot (`unseen_synth_150`, 50 clips / 10 unseen speakers)

| Engine | Empty | WER (Turbo) | WeSpk | MOS | Babble | Tag Leak | Literal |
|---|---:|---:|---:|---:|---:|---:|---|
| `teacher_61b` | 0 | 0.0631 | 0.8036 | 4.0238 | 0 | 0 | 9/10 |
| `stock` | 0 | 0.0678 | 0.7462 | 4.0606 | 6 | 0 | 10/10 |
| `v1_s2a` | 0 | 0.0568 | 0.7485 | 4.2008 | 3 | 0 | 10/10 |
| `v1_s2b` | 0 | 0.0457 | 0.7470 | 4.1901 | 3 | 0 | 10/10 |

## 5. Long-Form Premature-EOA Stress (`20` paragraphs, 35–60 words)

| Engine | Empty | Premature EOA | WER (Turbo) Neu/Exp | MOS | Tag Leak | Mean Dur | Flagged |
|---|---:|---:|---|---:|---:|---:|---|
| `stock` | 0 | 0/20 (0.0%) | 0.0224/0.0049 | 4.4026 | 0 | 14.67s | `none` |
| `v1_s2a` | 0 | 0/20 (0.0%) | 0.0246/0.0074 | 4.3116 | 0 | 14.02s | `none` |
| `v1_s2b` | 0 | 0/20 (0.0%) | 0.0224/0.0049 | 4.3139 | 0 | 13.95s | `none` |

## 6. Raw-LLM ITN Stress (`20` prompts: currency, times, units, acronyms, URLs)

| Engine | Empty | WER (Whisper-Turbo Raw) | Digit Recall |
|---|---:|---:|---|
| `stock` | 0 | 0.1949 | 53/54 (98.15%) |
| `v1_s2a` | 0 | 0.1795 | 53/54 (98.15%) |
| `v1_s2b` | 0 | 0.1641 | 53/54 (98.15%) |

Sample `v1_s2a` ITN mismatches:

- `itn_03` (3/3): ref=`The early train leaves at 06:45 AM from track 3.` | hyp=`The early train leaves at 6.45am from track 3`
- `itn_07` (3/3): ref=`Call the front desk at 555-0148 after 9:00 PM.` | hyp=`Call the front desk at 555-0148 after 9pm`
- `itn_08` (2/3): ref=`Archive the snapshot dated 2026-12-26 immediately.` | hyp=`Archive the snapshot dated December 26th, 2026 immediately.`
- `itn_11` (3/3): ref=`Wire £1,240.50 to account ending in 8832.` | hyp=`Wire £1240.50 to a count ending in 8832`
- `itn_17` (5/5): ref=`Ticket #4092 moved from P1 to P2 at 13:20.` | hyp=`Ticket number 4092 moved from P1 to P2 at 1320.`
- `itn_20` (4/4): ref=`Order 15 units of SKU-904B by Jan 5, 2027.` | hyp=`Order 15 units of shoe 904B by January 5th, 2027.`

## 7. Seat-2 Hard Go/No-Go Scorecard

| Gate | `v1_s2a` | `v1_s2b` |
|---|---|---|
| `long_form_eoa_le_2pct` | **PASS** (0/20 (0.0%), neu WER 0.0246) | **PASS** (0/20 (0.0%), neu WER 0.0224) |
| `unseen_wespk_ge_0p68` | **PASS** (0.7485 (stock 0.7462)) | **PASS** (0.747 (stock 0.7462)) |
| `itn_wer_le_8pct_digits_ge_95` | **FAIL** (WER 0.1795, digits 53/54 (98.15%)) | **FAIL** (WER 0.1641, digits 53/54 (98.15%)) |
| `tag_leak_le_2pct` | **PASS** (0/120 (0.00%)) | **PASS** (0/120 (0.00%)) |
| `literal_drop_le_2pct` | **PASS** (18/18 (0.00% drop)) | **PASS** (18/18 (0.00% drop)) |
| `short_ack_babble_le_3pct` | **FAIL** (2/18 (11.11%), WER 0.1087) | **FAIL** (4/18 (22.22%), WER 0.2174) |

## 8. Paired Bootstrap 95% CIs & Wilcoxon p-values

```json
{
  "v1_s2a_mix_p3_vs_stock": {
    "wespk": {
      "n": 120,
      "mean_diff": 0.079387,
      "ci_low": 0.062913,
      "ci_high": 0.100257,
      "wilcoxon_p": 0.0
    },
    "wer_whisper_turbo": {
      "n": 120,
      "mean_diff": -0.028592,
      "ci_low": -0.071273,
      "ci_high": 0.006008,
      "wilcoxon_p": 0.313359
    },
    "mos": {
      "n": 118,
      "mean_diff": -0.124122,
      "ci_low": -0.185417,
      "ci_high": -0.058199,
      "wilcoxon_p": 7.7e-05
    },
    "breath_floor_norm": {
      "n": 120,
      "mean_diff": 0.019867,
      "ci_low": 0.014294,
      "ci_high": 0.025856,
      "wilcoxon_p": 0.0
    }
  },
  "v1_s2b_mix_p3_vs_stock": {
    "wespk": {
      "n": 120,
      "mean_diff": 0.080123,
      "ci_low": 0.064604,
      "ci_high": 0.100625,
      "wilcoxon_p": 0.0
    },
    "wer_whisper_turbo": {
      "n": 120,
      "mean_diff": -0.01727,
      "ci_low": -0.062762,
      "ci_high": 0.022756,
      "wilcoxon_p": 0.587273
    },
    "mos": {
      "n": 118,
      "mean_diff": -0.106881,
      "ci_low": -0.163458,
      "ci_high": -0.050266,
      "wilcoxon_p": 0.001545
    },
    "breath_floor_norm": {
      "n": 120,
      "mean_diff": 0.018712,
      "ci_low": 0.012799,
      "ci_high": 0.024817,
      "wilcoxon_p": 0.0
    }
  },
  "v1_s2a_q8_p3_vs_stock": {
    "wespk": {
      "n": 120,
      "mean_diff": 0.081619,
      "ci_low": 0.064368,
      "ci_high": 0.102063,
      "wilcoxon_p": 0.0
    },
    "wer_whisper_turbo": {
      "n": 120,
      "mean_diff": -0.010059,
      "ci_low": -0.052538,
      "ci_high": 0.025808,
      "wilcoxon_p": 0.762419
    },
    "mos": {
      "n": 118,
      "mean_diff": -0.083531,
      "ci_low": -0.141357,
      "ci_high": -0.023323,
      "wilcoxon_p": 0.003633
    },
    "breath_floor_norm": {
      "n": 120,
      "mean_diff": 0.020061,
      "ci_low": 0.014476,
      "ci_high": 0.025975,
      "wilcoxon_p": 0.0
    }
  },
  "v1_s2b_vs_v1_s2a": {
    "wespk": {
      "n": 120,
      "mean_diff": 0.000737,
      "ci_low": -0.005044,
      "ci_high": 0.006778,
      "wilcoxon_p": 0.98224
    },
    "wer_whisper_turbo": {
      "n": 120,
      "mean_diff": 0.011323,
      "ci_low": -0.010107,
      "ci_high": 0.038469,
      "wilcoxon_p": 0.498194
    },
    "mos": {
      "n": 120,
      "mean_diff": 0.015985,
      "ci_low": -0.023077,
      "ci_high": 0.056406,
      "wilcoxon_p": 0.620624
    }
  }
}
```
