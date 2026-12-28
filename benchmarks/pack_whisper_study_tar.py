"""Pack the completed Whisper Steering Study WAVs + 8 LibriSpeech refs into a single tar for Modal L4 scoring."""
from __future__ import annotations

import json
import pathlib
import tarfile
import tempfile

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
STUDY_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "whisper_steering_study"
MANIFEST = STUDY_DIR / "manifest.json"
OUT_TAR = STUDY_DIR / "whisper_steering_study.tar"


def main() -> None:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = []
    refs_added: dict[str, str] = {}
    wav_files: list[tuple[pathlib.Path, str]] = []

    for e in man["entries"]:
        arm = e["arm"]
        iid = e["item_id"]
        spk = e["speaker_id"]
        wp = ROOT_DIR / e["wav"]
        rp = ROOT_DIR / e["ref_wav"]
        wav_arc = f"wavs/{arm}/{iid}.wav"
        ref_arc = f"refs/{spk}.wav"
        if wp.is_file():
            wav_files.append((wp, wav_arc))
        if spk not in refs_added:
            refs_added[spk] = ref_arc
            wav_files.append((rp, ref_arc))
        entries.append({
            "key": f"{arm}::{iid}",
            "arm": arm,
            "item_id": iid,
            "speaker_id": spk,
            "plain_text": e["plain_text"],
            "wav_tar": wav_arc,
            "ref_tar": ref_arc,
        })

    pack_manifest = {"schema": "voiceai.whisper_steering_score_pack/1", "n_entries": len(entries), "entries": entries}
    with tempfile.TemporaryDirectory() as td:
        mp = pathlib.Path(td) / "manifest.json"
        mp.write_text(json.dumps(pack_manifest, indent=2) + "\n", encoding="utf-8")
        with tarfile.open(OUT_TAR, "w") as tf:
            tf.add(mp, arcname="manifest.json")
            for src_p, arc in wav_files:
                tf.add(src_p, arcname=arc)
    print(f"[pack_ws] DONE: {len(entries)} entries, {len(refs_added)} refs, {OUT_TAR.stat().st_size} B -> {OUT_TAR}")


if __name__ == "__main__":
    main()
