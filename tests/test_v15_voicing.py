import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from voicing_metrics import compute_voicing_metrics


@pytest.mark.parametrize("x", [np.zeros(0), np.ones(639), np.zeros(16000),
                               0.001 * np.sin(np.arange(16000) * np.pi / 40)])
def test_unmeasurable_voicing(x):
    result = compute_voicing_metrics(x, 16000)
    assert result["active_frames"] == 0
    for name in ("voiced_frac", "yin_min_median", "hnr_db", "cpp_db"):
        assert result[name] is None


def test_active_noise_and_tone_are_measured():
    noise = np.random.default_rng(99).normal(0, 0.1, 16000)
    tone = 0.1 * np.sin(np.arange(16000) * np.pi / 40)
    for x, expected in [(noise, 0.0), (tone, 1.0)]:
        result = compute_voicing_metrics(x, 16000)
        assert result["active_frames"] > 0
        assert result["voiced_frac"] == expected
