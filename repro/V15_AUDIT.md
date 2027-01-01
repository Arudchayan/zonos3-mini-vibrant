# V1.5 evidence audit and response to review

Revision of commit `a005a8d55148d38823500e446d722ce45d6be42e`. The [paper](../paper/main.tex) reports completed measurements only. The [protocol](V15_PROTOCOL.md) predates the additional evaluations. See the [execution record](V15_EXPERIMENTS.md). No checkpoint was trained or changed. All JSON filenames below refer to [benchmarks/results](../benchmarks/results/).

## Evidence and changes

| Review issue | Evidence and status | Revision |
|---|---|---|
| A. Training hardware | Recorded in `v15_train_summary.json` and `stage1_reencoded_control.json`. The final run used an A100 80 GB, the pilots an A100 40 GB. | The title now describes resource-constrained inference. The 4 GB RTX 3050 Laptop measured synthesis. |
| B. Target representation | Recomputed from `stage1_reencoded_control.json` and `stage1_pilot_v1_train_pilot_full_muon_v1.json`. Agreement 0.24593 implies 75.407% disagreement across the 8,422-clip pack. Own-target differences were 0.0874 at initialization and 0.3600 at step 500. | Removed the entropy and loss-floor interpretations. The single-seed downstream comparison in `raw_vs_reencoded_eval.json` is mixed. The common-target comparison now shows a reversal across representations on 674 validation examples. |
| C. Whisper measurement | Recomputed the four-arm interaction and reprocessed all 816 original WAVs locally. See below. | Undefined periodicity is missing. Updated table, plots, captions, abstract and limitations. |
| D. Teacher guidance | Replayed the original 200-item analysis using the local manifest and saved neural scores. All 18 paired summaries, including intervals and signed-rank tests, matched `seed_tts_teacher_cfg10_ablation.json` at saved precision. | Distinguished rounded corpus WER from paired mean utterance WER. Removed claims of equivalence and a proven noise-transfer mechanism. Generation hardware and scoring runs differed in the historical comparison. The matched rerun scored 400 outputs in one batch and found 41 versus 34 edits. |
| E. Stock comparison | Matched 180 EmergentTTS and 200 Seed-TTS input IDs, source strings and seeds in the local manifest. The four studio voices each receive different sentences. Historical server overrides are unresolved. | Report configured systems. The new 400-pair comparison uses matching requests and reports the change between deployed checkpoints. |
| F. Perception | The historical preference records have one author and no rated cue adherence. | Removed rankings, figure and related claims from the manuscript and README. Historical data are unchanged. Acoustic periodicity measures signal structure. |
| G. Memory and speed | `vram_plateau_diag.json` contains log tails with temporary increases and returns to 188.34 MiB. `wave35_vram_ab.json` reports 672.8 MiB in both stream-reuse conditions. | Separated allocator and OS observations. Added p95 from 360 local requests. Neither concurrent ASR nor conversation latency was measured. |
| Related work | Checked [CoCoEmo](https://proceedings.mlr.press/v306/wang26he.html), [SteerSpeech](https://arxiv.org/abs/2610.10415), [speaking rate](https://arxiv.org/abs/2609.33810) and [intelligibility](https://arxiv.org/abs/2610.07647) against their publication records. | Described the scope relative to prior work. Added method equations from [the extraction code](../distill/modal_extract_steer_v15.py), acoustic references, benchmark scope and responsible use. |
| Release consistency | Both sections were already present in the original Markdown, under 4.8 and 4.9. | Updated both accounts and removed an obsolete figure link. The manuscript archive excludes the preference figure. |

## Whisper audit

The original `whisper_steering_study_scores.json` stays intact. The energy gate uses 40 ms windows every 10 ms at 16 kHz. A clip with no frame reaching both −45 dBFS RMS and 5% of maximum frame RMS has no denominator. Active noise can still measure zero. The corrected analysis uses available clips for each arm mean and complete items for each contrast. It retains low-energy failures in the count of scheduled clips.

| Student arm | Missing items | Usable clips | Revised mean voiced fraction |
|---|---|---:|---:|
| L7 0.75 | ls_7729_s6 | 47 | 0.1108 |
| L8 1.00 | ls_3575_s2, ls_3575_s5, ls_7729_s6 | 45 | 0.4134 |
| L8 1.25 | ls_3575_s5 | 47 | 0.3685 |
| L9 1.00 | ls_7729_s2 | 47 | 0.1340 |
| L9 1.25 | ls_7729_s6 | 47 | 0.0704 |

The interaction is combined minus tag alone minus steering alone plus plain. The analysis averages within each speaker and resamples eight speakers with replacement 10,000 times using seed 20261228. Percentile intervals condition on these six sentences. They do not account for choosing a layer or dose after viewing results.

| Treatment | Complete items | Estimate | 95% interval |
|---|---:|---:|---:|
| Archived zero coding | 48 | −0.27269 | [−0.39249, −0.13623] |
| Available measurements, equal speaker weights | 47 | −0.27092 | [−0.39162, −0.13394] |
| Scale each original waveform to −3 dBFS peak, then reapply gate | 48 | −0.24410 | [−0.35697, −0.11501] |

Equal item weights give −0.27108 for the 47 complete items. Peak scaling was an exploratory sensitivity choice made before reprocessing. It can amplify background noise. The direction persisted but the estimated magnitude decreased. No normalized audio was saved. The L7 0.75 minus upstream L9 1.80 difference in voiced fraction was +0.0040 [−0.0512, +0.0613] across 47 matched items. The 48-item WeSpeaker difference was +0.0535 [−0.0087, +0.1268]. Neither establishes equivalence or superiority.

## Public numeric supplement

- `v15_peak_voicing.json` stores the rescaled voiced fractions by arm and item. [Whisper replay](../benchmarks/audit_whisper.py) validates the 17 × 48 design and matched seeds, texts and speakers. Waveform regeneration needs the original audio.
- `v15_audit_inputs.json` uses the existing Seed-TTS ordinal prefix to join CFG 1.0 scores to the three archived arms. It contains no audio, reference text, hypotheses or personal speaker names. Reference lengths and edit counts use the normalization in [the CFG analysis](../benchmarks/analyze_seed_cfg10_ablation.py) and JiWER. They allow replay of WER and the paired tests without redistributing the private manifest. They cannot independently validate ASR transcripts.
- Across 2,190 words the teacher at 1.35 made 42 edits, Stock 39, V1.5 and teacher at 1.0 each 36. Paired teacher mean utterance WER changed by −0.38 percentage points [−0.97, +0.17], p = 0.3115148. The signed-rank test uses utterance differences. It is not a test of the corpus ratio.
- Timing arrays are [raw TTFA in ms, RTF] from each original eval-v1 results file, keyed by seed and prompt ID. Linear interpolation gives p95 of 193.75, 180.05 and 181.36 ms and RTF of 0.372, 0.374 and 0.363. All three combined gates failed. The replay reads the recorded gate decisions. It cannot independently remeasure the hardware.
- The historical public-subset replay gives WeSpeaker +0.0522 and Audiobox content enjoyment +0.0868 for EmergentTTS. The latter recovery ratio falls from 97.4% to 55.8% when the Cillian group is omitted. Voice and text vary together. The ratio cannot establish general teacher parity.

## Scope and provenance

The pack report records 16,304 synthetic base rows plus 2,649 expressive and 1,461 whisper repeats. Of 4,395 packed human examples, 2,783 entered the mixed dataset. They make up 12.0% of 23,197 rows before the split. The [training script](../distill/modal_v15_train_export.py) groups source IDs before `#dup`, shuffles with seed 20261227 and uses one row per validation group. This guards against copies with the same source key. It does not prove absence of other duplicates. Full historical split membership remains unverified.

The [packing entry point](../distill/modal_v15_real_speech_pack.py) augments its defaults using the local reference manifest when present. The manifest contains all 20 references. The defaults cover 11 of 20 and five of the eight whisper speakers. The saved report omits the actual exclusion list. We subsequently found no matches for these 20 speaker IDs among 218 speakers in the saved 4,395-row candidate pack. This cannot rule out exposure elsewhere.

The public generator passes common temperature and prefill arguments. [The request builder](../benchmarks/score_v1_suite.py) uses the supplied text with optional pause stripping. Adapter mode differences alone do not prove differing requests. The original manifest lacks final payloads. [Export inspection](inspect_v15_exports.py) found a further difference in embedding rows and tokenizer metadata, detailed in the [protocol](V15_PROTOCOL.md).

## Validation record

- The original audit passed 24 tests. The follow-up suite passed 28 tests. Four tests skipped private manifests, adapters or services. The adapter self-test and 30 calibration checks passed. All six historical SVGs regenerated. See [reproduction instructions](REPRODUCE.md).
- Numeric replay matched all 18 CFG contrasts. Local waveform analysis used Python 3.12, NumPy 2.1.3, SciPy 1.14.1 and SoundFile 0.14.0. Plotting used matplotlib 3.10.0. The clean replay also ran with NumPy 2.6.0 and SciPy 1.18.1. These versions describe this audit. Historical neural evaluator revisions were not fully recorded.
- All eight [snapshot hashes](HF_SNAPSHOT_SHA256SUMS.txt) and both upstream companions matched local copies after mapping flattened paths and the local BF16 filename. A repository-only run with `--allow-missing` checks just the adapter. The four steered deployment files total 1,161,180,800 bytes, excluding runtime, voices and optional sidecar.
- Before the new experiments, the extracted archive built in an empty directory with local MiKTeX pdfLaTeX, using Latin Modern for the PDF build. Three passes resolved references without overfull boxes. All 15 pages were inspected as rendered previews. Archive members match the source and six referenced images. This is a local build check, not an arXiv server acceptance test.
