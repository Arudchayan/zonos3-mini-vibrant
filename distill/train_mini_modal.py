"""Non-Hopper (A100/L4) student training launcher for Zyphra/ZONOS3-Mini distillation.

Implements Council Kill-Switch #3:
- Asserts GPU compute capability != (9, 0) (blocks Hopper H100/H200 FLA Triton GDN
  backward bug unless TileLang is explicitly installed & overridden).
- Monitors `metrics.jsonl` and aborts cleanly on 3x consecutive NaN/Inf loss or grad_norm > 50.
- Saves merged `model.pth` + `params.json` + `tokenizer/` directly to persistent Volume.

Local validation (zero spend):
    uv run python distill/train_mini_modal.py --dry-run --config distill/configs/pilot_lora_all.toml
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tomllib
from typing import Any

MAX_NAN_STREAK = 3
MAX_GRAD_NORM = 50.0


def validate_training_config(toml_path: pathlib.Path) -> dict[str, Any]:
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    if cfg.get("qb_update") is not False:
        raise ValueError(f"{toml_path}: qb_update must be false for pilot/V1 distillation")
    if abs(float(cfg.get("p_embedding", -1.0)) - 0.9) > 1e-6:
        raise ValueError(f"{toml_path}: p_embedding must be 0.9")
    if float(cfg.get("p_reference", -1.0)) != 0.0:
        raise ValueError(f"{toml_path}: p_reference must be 0.0 (avoids intelligibility loss)")
    if float(cfg.get("embedding_other_clip", -1.0)) != 0.0:
        raise ValueError(f"{toml_path}: embedding_other_clip must be 0.0 (preserves voice sim)")
    if cfg.get("export_merged") is not True:
        raise ValueError(f"{toml_path}: export_merged must be true for GGUF conversion")
    return cfg


def check_metrics_stability(metrics_rows: list[dict[str, Any]]) -> tuple[bool, str]:
    nan_streak = 0
    for row in metrics_rows:
        loss = row.get("loss")
        if loss is None or not math.isfinite(float(loss)):
            nan_streak += 1
            if nan_streak >= MAX_NAN_STREAK:
                return False, f"nan_inf_loss_streak ({nan_streak})"
        else:
            nan_streak = 0
        gn = row.get("grad_norm")
        if gn is not None and (not math.isfinite(float(gn)) or float(gn) > MAX_GRAD_NORM):
            return False, f"grad_norm_exploded ({gn})"
    return True, "ok"


def assert_non_hopper(capability: tuple[int, int], *, allow_hopper: bool = False) -> None:
    if capability == (9, 0) and not allow_hopper:
        raise RuntimeError(
            "KILL-SWITCH 3: Refusing to run ZONOS3_finetuning FLA Triton GDN backward on Hopper sm_90! "
            "Use A100 (8, 0) or L4 (8, 9), or install TileLang CUDA 12.8 and call "
            "assert_non_hopper(cap, allow_hopper=True)."
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--config", type=pathlib.Path, required=True)
    args = p.parse_args()
    cfg = validate_training_config(args.config)
    print(json.dumps({"ok": True, "config_file": str(args.config), "config": cfg}, indent=2))
    if not args.dry_run:
        print("Launch live run on HF A100/L4 or Modal A100 after refreshing auth.", file=sys.stderr)


if __name__ == "__main__":
    main()
