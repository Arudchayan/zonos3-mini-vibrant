"""Modal L40S Pairwise Multimodal Audio-LLM Judge (`Qwen/Qwen2.5-Omni-7B`, Apache-2.0).

Scores pairwise blind clips with **A/B + B/A order swap** to eliminate position bias, judging:
  - inline acting-cue adherence (`[sigh]`, `[whisper]`, `[laugh]`, `[chuckle]`, `[gasp]`, custom cues)
  - human naturalness, pacing, and absence of micro-babble / voice drift

Modes:
  - `--mode calibrate`: Runs FIRST on the user's 44 human-voted clips from
    `/vol/eval_v1_bundle/v1_eval_bundle.tar` (comparing `v1_teacher_61b_ceiling` vs `v1_s2a_mix_p3`
    vs `v1_base_stock_p3`) to verify agreement with human blind ears (target >= 70% on expressive!).
  - `--mode compare`: Runs pairwise comparison on a bundle `/vol/eval_v1_bundle/<bundle>.tar`.

Usage:
    uvx --from modal modal run distill/modal_audio_llm_judge.py --mode calibrate
"""
from __future__ import annotations

import json
import pathlib
import re
import tarfile
import time
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-audio-judge"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
L40S_HOURLY_USD = 1.95

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

judge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1", "ffmpeg")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1",
        "pip install --no-cache-dir 'transformers>=4.51.3' accelerate soundfile librosa "
        "qwen-omni-utils 'numpy<2.5' 'huggingface_hub>=0.28' hf-transfer",
    )
)

app = modal.App(APP_NAME)


def _parse_choice(txt: str) -> str:
    t = txt.strip().upper()
    m = re.search(r"\b(TIE|CLIP\s*A|CLIP\s*B|A|B)\b", t)
    if not m:
        return "TIE"
    tok = m.group(1).replace(" ", "")
    if tok in ("CLIPA", "A"):
        return "A"
    if tok in ("CLIPB", "B"):
        return "B"
    return "TIE"


@app.function(image=judge_image, gpu="L40S", cpu=4, memory=32768, timeout=1800, volumes={VOL_PATH: vol})
def run_pairwise_judge(pairs: list[dict[str, Any]], bundle_vol_path: str = "/vol/eval_v1_bundle/v1_eval_bundle.tar") -> dict[str, Any]:
    import soundfile as sf
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    t0 = time.monotonic()
    work = pathlib.Path("/tmp/judge_work")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_vol_path, "r") as tf:
        tf.extractall(work)

    print(f"[judge] loading {MODEL_ID} in bf16 on {torch.cuda.get_device_name(0)}...", flush=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.disable_talker()
    model.eval()
    print(f"[judge] loaded in {time.monotonic()-t0:.1f}s; judging {len(pairs)} order-swapped pairs...", flush=True)

    def _ask_one(prompt_text: str, bucket: str, wav_a: pathlib.Path, wav_b: pathlib.Path) -> tuple[str, str]:
        import librosa

        sys_msg = (
            "You are a strict blind speech-synthesis judge. Listen carefully to Clip A and Clip B for the requested line. "
            "Prioritize: (1) faithfulness to any inline acting cues in brackets like [sigh], [whisper], [laugh], [gasp], [chuckle], "
            "(2) natural human emotion, pacing, and pauses, (3) clean pronunciation with NO trailing extra words/'um' or glitches. "
            "Reply with ONLY one token: A, B, or TIE."
        )
        user_msg = [
            {"type": "text", "text": f"Bucket: {bucket}\nRequested text: {prompt_text}\nClip A:"},
            {"type": "audio", "audio": str(wav_a)},
            {"type": "text", "text": "Clip B:"},
            {"type": "audio", "audio": str(wav_b)},
            {"type": "text", "text": "Which clip is better overall? Answer ONLY A, B, or TIE."},
        ]
        conv = [
            {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
            {"role": "user", "content": user_msg},
        ]
        text_in = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        sr = processor.feature_extractor.sampling_rate
        audios = [
            librosa.load(str(wav_a), sr=sr, mono=True)[0],
            librosa.load(str(wav_b), sr=sr, mono=True)[0],
        ]
        inputs = processor(text=text_in, audio=audios, return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False, return_audio=False)
        if isinstance(out_ids, tuple):
            out_ids = out_ids[0]
        gen = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return _parse_choice(gen), gen.strip()

    results = []
    for i, pr in enumerate(pairs, 1):
        pa, pb = work / pr["audio_a"], work / pr["audio_b"]
        if not pa.is_file() or not pb.is_file():
            continue
        c1, raw1 = _ask_one(pr["text"], pr["bucket"], pa, pb)
        c2, raw2 = _ask_one(pr["text"], pr["bucket"], pb, pa)
        # Map swapped answer back to original A/B frame
        c2_mapped = "B" if c2 == "A" else ("A" if c2 == "B" else "TIE")
        if c1 == c2_mapped:
            final = c1
        elif "TIE" in (c1, c2_mapped):
            final = c1 if c2_mapped == "TIE" else c2_mapped
        else:
            final = "TIE"  # position-inconsistent -> tie
        results.append({
            **pr,
            "vote_ab": c1,
            "vote_ba_mapped": c2_mapped,
            "winner": final,
            "consistent": c1 == c2_mapped,
            "raw_ab": raw1,
            "raw_ba": raw2,
        })
        if i % 10 == 0 or i == len(pairs):
            print(f"[judge] {i}/{len(pairs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    el = time.monotonic() - t0
    return {"schema": "voiceai.audio_llm_judge/1", "model": MODEL_ID, "elapsed_s": round(el, 1), "est_l40s_usd": round((el / 3600.0) * L40S_HOURLY_USD, 4), "results": results}


@app.local_entrypoint()
def main(mode: str = "calibrate") -> None:
    if mode == "calibrate":
        ev = {json.loads(l)["id"]: json.loads(l) for l in pathlib.Path("benchmarks/data/eval_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        p_new = pathlib.Path(r"C:\Users\DELL\Downloads\eval_v1_blind_answers_20261226 (1).json")
        p_old = pathlib.Path(r"C:\Users\DELL\Downloads\eval_v1_blind_answers_20261226.json")
        ans_path = p_new if p_new.is_file() else p_old
        print(f"[local] calibrating on {ans_path}")
        ans = json.loads(ans_path.read_text(encoding="utf-8"))["answers"]
        key = {g["prompt_id"]: g for g in json.loads(pathlib.Path("data/voice_lab/eval_v1_runs/v1_eval_key.json").read_text(encoding="utf-8"))["groups"]}

        # Build pairwise calibration set: ALL expressive (12) + short_ack (6) + neutral (6) voted by user
        pairs: list[dict[str, Any]] = []
        for pid, val in ans.items():
            w = val.get("best")
            if not w or pid not in ev or pid not in key:
                continue
            bk = ev[pid]["bucket"]
            if bk not in ("expressive", "short_ack"):
                continue
            mp = key[pid]["mapping"]
            human_win = mp[w]["run_id"] if w in mp else "TIE"
            # Teacher vs s2a for expressive; Stock vs s2a for short_ack
            if bk == "expressive":
                a_id, b_id = "v1_teacher_61b_ceiling", "v1_s2a_mix_p3"
            else:
                a_id, b_id = "v1_base_stock_p3", "v1_s2a_mix_p3"
            pairs.append({
                "id": pid,
                "bucket": bk,
                "text": ev[pid]["text"],
                "engine_a": a_id,
                "engine_b": b_id,
                "audio_a": f"audio/eval/{a_id}/{pid}.flac",
                "audio_b": f"audio/eval/{b_id}/{pid}.flac",
                "human_winner": human_win,
            })
        res = run_pairwise_judge.remote(pairs=pairs)
        # Compute calibration accuracy vs human
        by_bk: dict[str, dict[str, int]] = {}
        for r in res["results"]:
            bk = r["bucket"]
            st = by_bk.setdefault(bk, {"n": 0, "paired_n": 0, "agree": 0, "agree_incl_tie": 0, "consistent": 0, "win_a": 0, "win_b": 0, "tie": 0})
            st["n"] += 1
            if r["consistent"]:
                st["consistent"] += 1
            st["win_" + r["winner"].lower()] = st.get("win_" + r["winner"].lower(), 0) + 1
            jwin = r["engine_a"] if r["winner"] == "A" else (r["engine_b"] if r["winner"] == "B" else "TIE")
            if r["human_winner"] in (r["engine_a"], r["engine_b"]):
                st["paired_n"] += 1
                if jwin == r["human_winner"]:
                    st["agree"] += 1
                    st["agree_incl_tie"] += 1
            elif r["human_winner"] == "TIE" and jwin == "TIE":
                st["agree_incl_tie"] += 1
        res["calibration_summary"] = {
            k: {
                **v,
                "agree_pct": round(v["agree"] / max(1, v["paired_n"]) * 100.0, 1),
                "agree_all_pct": round(v["agree"] / max(1, v["n"]) * 100.0, 1),
            }
            for k, v in sorted(by_bk.items())
        }
        out = pathlib.Path("benchmarks/results/audio_llm_judge_calibration.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res["calibration_summary"], indent=2))
        print(f"[local] wrote {out} (elapsed={res['elapsed_s']}s, est=${res['est_l40s_usd']})")
