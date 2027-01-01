"""Read GGUF metadata and compare schemas. Does not run inference."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from gguf import GGUFReader


def inspect(path):
    with path.open("rb") as stream:
        print(path.name, hashlib.file_digest(stream, "sha256").hexdigest())
    model = GGUFReader(str(path))
    schema = {t.name: (t.tensor_type.name, list(map(int, t.shape))) for t in model.tensors}
    print(len(schema), Counter(dtype for dtype, _ in schema.values()))
    spec = json.loads(model.fields["zonos3.text_tokenizer_spec"].contents())
    return schema, spec, model.fields["zonos3.tokenizer.json"].contents()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("vibrant", type=Path)
    args = parser.parse_args()
    a, x, tok_a = inspect(args.stock)
    b, y, tok_b = inspect(args.vibrant)
    print("Same embedded tokenizer JSON:", tok_a == tok_b)
    print("Different tokenizer fields:", sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k)))
    for name in sorted(a.keys() | b.keys()):
        if a.get(name) != b.get(name):
            print(name, a.get(name), b.get(name))


if __name__ == "__main__":
    main()
