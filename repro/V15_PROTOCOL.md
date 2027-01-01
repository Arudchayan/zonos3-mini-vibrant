# V1.5 comparison protocol

The [original design](https://github.com/Arudchayan/zonos3-mini-vibrant/blob/7c14f86668ff9288e059033fd084bd44ce685e1a/repro/V15_PROTOCOL.md) was frozen before scoring. Compare the protocol below with the [execution record](V15_EXPERIMENTS.md).

## 1. Matched Stock and V1.5 comparison

Estimate the change from Stock to the V1.5 checkpoint under one shared deployment configuration. Reuse of historical scores would be preferable, but the manifest lacks effective settings. There is no verified second set of historical overrides to justify a factorial run.

### Input compatibility comes first

Run `uv run --with gguf python repro/inspect_v15_exports.py STOCK.gguf VIBRANT.gguf` with Python 3.12. The local Stock SHA-256 is `66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec`. V1.5 matches the mixed backbone in the [snapshot manifest](HF_SNAPSHOT_SHA256SUMS.txt). The local server executable SHA-256 is `c34a0fb6ec7bc7b8d930fbd25d94db048086b4db6527dba84d07cea990a3f8cb`.

Both exports have 190 equally named tensors with matching storage types. The F16 text embedding has 8,197 rows in Stock and 8,340 in V1.5. Embedded tokenizer JSON matches, but V1.5 also defines phoneme, start and pause markers. Before scaling up, compare effective token IDs including start and end markers, reference embeddings, stop rules, backend flags and request payloads for every prompt. Confirm that each model loads its own expert sidecar or disable sidecars for both. Compare export procedures and base checkpoint provenance. Identify the actual speaker IDs in the training pack before claiming holdout.

If input tokens or export procedures cannot be matched, stop and report the discrepancy. A comparison of exported systems would have a different interpretation. Do not silently drop affected prompts or alter weights. Even a matched checkpoint contrast cannot isolate direct-token supervision from the other training choices.

### Design and execution

- [Frozen pair manifest](v15_matched_pairs.csv) contains 20 reference file hashes × 10 sentences × 2 seed replicates, or 400 pairs and 800 scheduled outputs. Six neutral sentences reuse the controlled study. Two short replies and two tagged sentences probe failure modes. They are descriptive checks with limited coverage. These prompts are not a fresh generalization benchmark.
- All 20 available reference identities are included. The prior 20-speaker neutral comparison in `v15_wave3_eval.json` has a paired WeSpeaker SD of 0.04145. A rough single-sentence t interval half-width is 2.093 × 0.04145 / √20 ≈ 0.0194. This is a planning scale only. It is not a power guarantee for other metrics. Repeated seeds quantify sampling variation without multiplying the number of independent speakers.
- Use the same local RTX 3050 Laptop server, codec, reference encoder, English text, embedding mode, batch 1, temperature 0.25, prefill 3, prefix streaming and relaxed compressor. Disable steering and automatic tag routing for both. Preserve literal inline tags for tagged inputs. Set the common frame limit to 450 and timeout to 90 seconds. Freeze remaining sampling defaults, normalization, effective tokenization, server and evaluator hashes before any scored run.
- Alternate model order across balanced speaker blocks. Start with the first reference and one seed per category on each model. Count these six outputs in the total only if no settings change. Store actual request metadata, timing, waveform hashes, errors and attempt numbers. Retry infrastructure failures once and retain the original event. Keep model failures. Stop if configuration or reference checks fail.
- Score paired outputs in the same pinned evaluator environment. Record package versions, evaluator checkpoint revisions, order, random seeds and exceptions. Reconcile each scheduled pair ID exactly once per arm. Do not omit missing WAVs silently.

### Analysis before seeing new scores

All contrasts are V1.5 minus Stock. Report these four dimensions separately, including failures and uncertainty. There is no aggregate winner.

| Outcome | Definition |
|---|---|
| Intelligibility | Corpus word errors divided by reference words, using Whisper large-v3-turbo and the historical English normalization. Strip cues from references. Count missing and silent outputs as full deletions in the scheduled analysis. Also report complete pairs. |
| Speaker similarity | Mean paired difference in WeSpeaker ResNet34 cosine against the same reference. |
| Predicted quality | Separate paired differences for UTMOSv2, UTMOS22, Audiobox content enjoyment and production quality. Neither agreement nor disagreement among predictions establishes perception. |
| Reliability | Count unique failed requests over 400 per model. Break out errors, missing or empty waveforms, peak below 0.001, frame-cap hits, timeouts and ASR detection of a literal cue. Report cue leakage separately over 80 tagged outputs per model. Retain overlapping reason counts. |

Use equal reference weights and paired seeds. Recompute corpus ratios within each resample. Give 95% percentile intervals from 10,000 draws with seed 20270101. Resample speakers and prompts independently with replacement, keeping both arms and both seeds together and preserving the 6/2/2 prompt mix. Show speaker-only intervals conditional on these prompts and leave-one-speaker-out ranges. Very small categories and rare failures limit inference. Report counts even if the bootstrap degenerates. Use estimation only, with no confirmatory significance tests or equivalence claims. Label intervals as marginal.

For metrics without a valid failure score, report complete pair counts and missingness by arm. Show sensitivity using the metric bounds for cosine and the observed pooled range for predictions, explicitly labeling the latter as scenarios. Report model failures separately from scorer failures. Keep results for each seed and category.

## 2. Optional experiments

**Pilot cross-entropy.** Check both pilot weight files, vocabulary, validation ID intersection, masking, token delay, frame alignment and condition rows. Use the same scorer with dropout off to evaluate each checkpoint on both representations over the same held-out items. Report token-weighted loss by cell and paired differences within each column with source-group intervals. Do not infer intrinsic entropy from these results. If IDs or checkpoints cannot be verified, stop. No retraining is proposed.

**Teacher guidance.** The 200-item paired analysis is now reproducible. If evaluator drift is a priority, rescore the two saved teacher sets in one pinned batch. This still leaves the H200/H100 generation confound. A matched rerun would generate both CFG values with the same model revision, platform, software, prompts, seeds and references and score them together. Report corpus and mean utterance WER separately. No equivalence margin was established.
