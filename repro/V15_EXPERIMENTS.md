# V1.5 follow-up experiments

The [design and pair manifest](V15_PROTOCOL.md) were committed at 7c14f86 before the new runs. We used existing checkpoints. The results are conditional on one training run per model, the stated voices and the chosen prompts. The intervals describe evaluation uncertainty.

## Matched checkpoint results

| Outcome | Stock | V1.5 | Change | 95% interval |
|---|---:|---:|---:|---:|
| Corpus WER (%) | 4.23 | 3.32 | -0.92 | [-2.34, +0.13] |
| Mean utterance WER (%) | 6.34 | 2.88 | -3.47 | [-8.25, -0.19] |
| WeSpeaker | 0.658 | 0.623 | -0.035 | [-0.060, -0.013] |
| UTMOSv2 | 3.246 | 3.256 | +0.010 | [-0.095, +0.108] |
| UTMOS22 | 4.243 | 4.137 | -0.106 | [-0.225, +0.0004] |
| Audiobox CE | 5.736 | 5.836 | +0.099 | [-0.075, +0.263] |
| Audiobox PQ | 7.057 | 7.155 | +0.099 | [-0.139, +0.329] |
| Flagged outputs | 0/400 | 0/400 | 0 | No variation to estimate uncertainty |

The table reports V1.5 minus Stock using unrounded means. WER changes are in percentage points. We resampled speakers and prompts independently, retaining paired seeds and the six neutral, two short and two tagged prompts per draw (10,000 draws, seed 20270101). Intervals are marginal. The primary WER weights words. The supplementary utterance mean gives short replies more influence.

V1.5 made 130 errors to Stock's 166 over 3,920 reference words. The two short replies accounted for 27 of the 36 fewer errors (30 to 3 across 160 words). Neutral prompts went from 136 to 122 errors over 3,160 words and tagged prompts from zero to five over 600 words. The two seed replicates each gave 18 fewer errors. Resampling only speakers yields a corpus WER interval of [−1.96, −0.08] percentage points. Including prompt variation widens it to include zero. The ten prompts cannot establish a general intelligibility gain.

Speaker similarity fell, especially on tagged inputs (mean change −0.093 versus −0.008 on neutral inputs). Leaving out one speaker at a time gave overall changes from −0.037 to −0.032. All four predicted-quality intervals include zero. Every output was scorable. Neither system had any of the screened failures in 400 requests, including zero detected cue read-alouds in 80 tagged outputs per arm. These zero counts cannot establish equal reliability. The historical deployment gates tested other conditions.

## Numeric replay

Run `python repro/v15_experiments.py` from the repository root with NumPy installed. Pass `cross`, `teacher` or `matched` to select one analysis. The script writes summaries under `benchmarks/results/`. All use 10,000 bootstrap replicates from seed 20270101. Source audio, embeddings and teacher transcripts stay outside the repository. Recreating the observations requires the original inputs and the software listed below. Modal entry points use GPU credits.

## Stock and V1.5

The [upstream release notes](https://github.com/Zyphra/ZONOS3-Mini/blob/9d9dfaae33f8b8303f22966e7b047fb976f261b2/docs/release_checkpoints.md) identify the released LM directory as rate30_20k_r2grpo. The [converter instructions](https://github.com/Zyphra/ZONOS3-Mini/blob/9d9dfaae33f8b8303f22966e7b047fb976f261b2/servers/ggml/docs/INTERNALS.md) and [training export](../distill/modal_v15_train_export.py) use the same mixed post-training quantization layout. The local Stock download metadata identifies Hub revision 8843977b1f3340c2bd8d7082692809ad5189e33c. We did not re-export the original Stock weights or establish a byte-for-byte match to the original converter build.

The 143 extra rows in V1.5 support optional markers. The tokenizer JSON, offsets and boundary IDs match. We disabled text normalization, immediate start and automatic short-text expansion. All ten ASCII inputs, including both literal cues, gave identical IDs with both GGUF tokenizers. We also built [the native check](v15_native.cpp) with the runtime source tree's zonos3-tokenizer.cpp and zonos3-text.cpp, using C++17 and the GGML src and vendor include directories. Both files matched upstream revision 9d9dfaae byte for byte. All ten ID lists including BOS and EOS matched the Python implementation for both exports. This is a source-level cross-check. The server binary does not return token traces.

```
uv run --python 3.12 --with gguf --with tokenizers==0.22.2 python repro/v15_tokens.py STOCK.gguf V15.gguf NATIVE_EXE
python benchmarks/v15_render.py VOICEAI_ROOT EMPTY_OUTPUT_DIRECTORY --full
modal run distill/modal_v15_score.py --kind matched --source OUTPUT_DIRECTORY
```

The renderer requires the historical VoiceAI adapter, reference WAVs and custom Windows server. Both arms used the same CPU backbone path, GPU Q5_K codec decoder, relaxed compressor on assembled PCM, explicit seed, 450-frame cap and embedding computed once per reference. Each backbone created a fresh expert sidecar in the study directory, keyed by the backbone SHA-256. The two sidecar hashes differed. See [settings and digests](../benchmarks/results/v15_matched_settings.json). The smoke check used prompts 1, 7 and 9 for the first reference in both arms. After this check we alternated arm order across blocks of five speakers. We retained the six smoke outputs and verified the paired request digests. Per-clip times include client and compression overhead. They are excluded from the historical latency benchmark.

We matched the 20 numeric reference IDs against 218 speaker IDs in the saved candidate pack (4,395 real-speech rows). None matched. The 216 speakers used for fine-tuning are a subset according to the packing code and training summary. This test does not cover other corpora. See [the read-only inventory script](../distill/modal_v15_probe.py).

The paired analysis independently resamples 20 speakers and prompts within each of the 6/2/2 categories. It retains both seed replicates per cell. The seed values vary across slots, so the replicate summaries separate the first and second draws per slot. WER is the ratio of total edits to total reference words. The ASR references exclude cue text. A cue flag means an exact word match to whisper or sigh in the tagged subset. For the frame-cap screen we use at least 441 decoded frames before compression (450 steps less nine codebook delays). This is an audio-length proxy. Missing or silent audio incurs full deletions. Scorer failures should be investigated separately. Each predictive metric uses pairwise-complete observations. The JSON includes marginal intervals, speaker-only intervals, leave-one-speaker-out ranges, and category and replicate differences.

## Pilot checkpoints

Run `modal run distill/modal_v15_cross.py` for the first eight validation sources and add `--full` for the matrix. The functions read the private packs without modifying them. Both training argument files matched apart from input and output paths. All 8,422 source IDs matched in order and had identical frame counts. The upstream trainer at 95a7cf10 reconstructed 7,748 training and 674 validation sources. Each source ID occurs once. Deterministic conditioning follows the original split seed and draw policy, including its condition masking. The language model is in evaluation mode. We verified that the target masks, end markers, text IDs, sequence boundaries, speaker embeddings and condition rows match across target representations.

Each row in `v15_cross.json` stores the source index, supervised token count, unweighted mean negative log probability and mean with codebook zero weighted threefold. The latter reproduces the trainer's objective. We do not count padding. Within each target column we compare the two models using the same histories. The paired bootstrap samples sources and recomputes the token-weighted contrast. Across columns the histories also change. The absolute difference between columns does not identify intrinsic entropy.

## Teacher guidance

The same H100 loaded one q8 teacher and registered 200 reference voices once. We used the original Seed-TTS EN archive, English normalization, pauses enabled, and per-request sampling seed 20270101 plus the zero-based prompt index. We alternated submission order within pairs. Both settings used the same cached engine revision afdf4d00. The software revision, teacher config hash and input archive hash are recorded in the output. All 400 outputs reached a normal stop. The two arms share one shuffled L4 scoring batch. Intervals resample whole pairs, using CFG 1.0 minus CFG 1.35 throughout.

```
modal run distill/modal_v15_guidance.py --out PRIVATE_TEACHER.tar
modal run distill/modal_v15_score.py --kind teacher --source PRIVATE_TEACHER.tar
```

## Scoring provenance

Both experiments use the same scoring image recipe. We limited OpenBLAS, OpenMP, MKL and PyTorch CPU threads to one in the Stock and V1.5 batch to reduce CPU contention. Both arms in that batch share this setting. Each paired batch loads one copy of each evaluator. Scores use Whisper large-v3-turbo with English decoding and beam size one, WeSpeaker ResNet34 cosine, UTMOSv2, UTMOS22 and Audiobox CE and PQ. The scorer records installed packages and hashes of detected weight files. The build recipe includes moving dependencies, so check these records before comparing numbers across future runs. No perceptual conclusion follows from these scores alone.

The installed package lists and all 19 recorded weight-file digests matched across the two L4 jobs. No scorer outputs were missing. The first eight-item pilot check completed on the GPU but returned a PyTorch version object that could not deserialize locally. We converted it to a string before the full run. The full analysis uses only the complete run.
