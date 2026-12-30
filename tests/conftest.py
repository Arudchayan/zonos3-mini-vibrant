"""Test-only shim for the optional private `utils` helper module.

The public checkout omits the workstation-private `utils` package. Install the small
pure-Python helpers needed by public benchmark modules only when the real module is absent;
never shadow real modules or fake `voice_lab`/`voiceai`/`r5_adapters`.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import types

import numpy as np


def _available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


if not _available("utils"):
    utils = types.ModuleType("utils")
    utils.__test_stub__ = True

    def normalize_text(text: str) -> str:
        s = str(text).lower().replace("\u2019", "'")
        s = re.sub(r"[^a-z0-9'\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def compute_wer(refs: list[str], hyps: list[str]) -> float:
        total_errors = 0
        total_words = 0
        for ref, hyp in zip(refs, hyps):
            r = normalize_text(ref).split()
            h = normalize_text(hyp).split()
            total_words += len(r)
            dp = list(range(len(h) + 1))
            for i, rw in enumerate(r, 1):
                ndp = [i]
                for j, hw in enumerate(h, 1):
                    ndp.append(min(dp[j] + 1, ndp[j - 1] + 1, dp[j - 1] + (rw != hw)))
                dp = ndp
            total_errors += dp[-1]
        return (total_errors / total_words) if total_words else 0.0

    def percentile(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        return float(np.percentile(np.asarray(values, dtype=np.float64), q * 100.0))

    class ResourceMonitor:
        def __init__(self, *args, **kwargs) -> None:
            pass

    utils.normalize_text = normalize_text
    utils.compute_wer = compute_wer
    utils.percentile = percentile
    utils.ResourceMonitor = ResourceMonitor
    sys.modules["utils"] = utils
