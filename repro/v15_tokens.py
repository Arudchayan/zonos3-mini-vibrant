"""Compare all prompts with text normalization, immediate start and short-text expansion off."""

from pathlib import Path
from tokenizers import Tokenizer
from inspect_v15_exports import inspect
import csv
import json
import subprocess
import sys


def check(stock, tuned, native=None):
    a, x, t = inspect(stock)
    b, y, u = inspect(tuned)
    assert t == u
    assert a.keys() == b.keys() and [k for k in a if a[k] != b[k]] == [
        "text_embd.weight"
    ]
    print(
        "Spec differences",
        sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k)),
    )
    with Path(__file__).with_name("v15_matched_pairs.csv").open() as f:
        prompts = {r["prompt"]: r["text"] for r in csv.DictReader(f)}

    def ids(s, v):
        tok = Tokenizer.from_str(v)
        assert (s["offset"], s["bos"], s["eos"]) == (4, 2, 3)
        return {
            k: [2] + [i + 4 for i in tok.encode(p, add_special_tokens=False).ids] + [3]
            for k, p in prompts.items()
        }

    assert all(p.isascii() for p in prompts.values())
    tokens = ids(x, t)
    assert tokens == ids(y, u) and len(tokens) == 10
    assert max(max(i) for i in tokens.values()) < 8196
    if native:
        for schema, spec, raw in [(a, x, t), (b, y, u)]:
            extra = schema["text_embd.weight"][1][1] - 8197
            lines = [json.dumps(json.loads(raw)), json.dumps(spec), *prompts.values()]
            result = subprocess.check_output(
                [str(native), str(extra)], input="\n".join(lines) + "\n", text=True
            )
            actual = [list(map(int, line.split())) for line in result.splitlines()]
            assert actual == list(tokens.values()), actual
            print("Native token check", extra, len(actual))
    print(tokens)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
