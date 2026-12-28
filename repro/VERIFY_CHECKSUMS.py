"""Read-only SHA-256 verifier for ZONOS3-Mini-Vibrant (v1.5.0) release artifacts.

Works cleanly from any working directory inside either the public GitHub checkout
(`repro/VERIFY_CHECKSUMS.py`) or the full workspace (`release/repro/VERIFY_CHECKSUMS.py`).

Usage:
    python repro/VERIFY_CHECKSUMS.py --sums repro/HF_SNAPSHOT_SHA256SUMS.txt --model-root /path/to/hf-snapshot
    python repro/VERIFY_CHECKSUMS.py --sums repro/HF_SNAPSHOT_SHA256SUMS.txt --model-root . --allow-missing
    python repro/VERIFY_CHECKSUMS.py --sums repro/SHA256SUMS.txt --model-root /path/to/workstation-root --check-reports
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

REPRO_DIR = pathlib.Path(__file__).resolve().parent
# Detect public repo layout (repro/ at root) vs workspace layout (release/repro/)
ROOT_DIR = REPRO_DIR.parent if (REPRO_DIR.parent / "benchmarks" / "results").is_dir() else REPRO_DIR.parent.parent
DEFAULT_SUMS = REPRO_DIR / "HF_SNAPSHOT_SHA256SUMS.txt"
CHUNK_BYTES = 16 * 1024 * 1024


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sums_file(sums_path: pathlib.Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed line {lineno} in {sums_path}: {raw!r}")
        expected_hex, rel_path = parts[0].lower(), parts[1].strip().lstrip("*")
        if len(expected_hex) != 64 or any(c not in "0123456789abcdef" for c in expected_hex):
            raise ValueError(f"Invalid SHA-256 hex on line {lineno} in {sums_path}: {expected_hex!r}")
        entries.append((expected_hex, rel_path))
    return entries


def _check_report_cross_refs(results_by_rel: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    train_summary_path = ROOT_DIR / "benchmarks" / "results" / "v15_train_summary.json"
    if train_summary_path.is_file():
        ts = json.loads(train_summary_path.read_text(encoding="utf-8"))
        mapping = [
            ("v15-q4_0-exp-q8_0-mix.gguf", ts.get("exports", {}).get("gguf_mix", {}).get("sha256")),
            ("distill/v15-q4_0-exp-q8_0-mix.gguf", ts.get("exports", {}).get("gguf_mix", {}).get("sha256")),
            ("v15-q8_0.gguf", ts.get("exports", {}).get("gguf_q8", {}).get("sha256")),
            ("distill/v15-q8_0.gguf", ts.get("exports", {}).get("gguf_q8", {}).get("sha256")),
            ("model.safetensors", ts.get("exports", {}).get("safetensors", {}).get("sha256")),
            (
                "distill/v15-step1200-q4_0-exp-q8_0-mix.gguf",
                ts.get("intermediate_exports", {}).get("step_1200", {}).get("gguf_mix", {}).get("sha256"),
            ),
            (
                "distill/v15-step1800-q4_0-exp-q8_0-mix.gguf",
                ts.get("intermediate_exports", {}).get("step_1800", {}).get("gguf_mix", {}).get("sha256"),
            ),
        ]
        for rel, rep_sha in mapping:
            row = results_by_rel.get(rel)
            if row is not None and row.get("actual_sha256") and rep_sha:
                checks.append(
                    {
                        "file": rel,
                        "source": "benchmarks/results/v15_train_summary.json",
                        "expected_report_sha256": rep_sha,
                        "actual_sha256": row["actual_sha256"],
                        "match": row["actual_sha256"] == rep_sha.lower(),
                    }
                )
    steer_report_path = ROOT_DIR / "benchmarks" / "results" / "steer_v15_report.json"
    if steer_report_path.is_file():
        sr = json.loads(steer_report_path.read_text(encoding="utf-8"))
        rep_sha = sr.get("gguf", {}).get("sha256")
        for rel in ("steering/steer_v15.gguf", "distill/steer_v15.gguf"):
            row = results_by_rel.get(rel)
            if row is not None and row.get("actual_sha256") and rep_sha:
                checks.append(
                    {
                        "file": rel,
                        "source": "benchmarks/results/steer_v15_report.json",
                        "expected_report_sha256": rep_sha,
                        "actual_sha256": row["actual_sha256"],
                        "match": row["actual_sha256"] == rep_sha.lower(),
                    }
                )
    return checks


def verify_checksums(
    sums_path: pathlib.Path,
    model_root: pathlib.Path,
    *,
    allow_missing: bool = False,
    only_filters: list[str] | None = None,
    check_reports: bool = False,
) -> tuple[dict[str, Any], int]:
    entries = parse_sums_file(sums_path)
    if only_filters:
        low_filters = [f.lower() for f in only_filters]
        entries = [(h, r) for h, r in entries if any(f in r.lower() for f in low_filters)]

    results: list[dict[str, Any]] = []
    by_rel: dict[str, dict[str, Any]] = {}
    ok_count = 0
    mismatch_count = 0
    missing_count = 0

    for expected_hex, rel_path in entries:
        target = model_root / pathlib.Path(rel_path)
        if not target.is_file():
            missing_count += 1
            rec = {
                "file": rel_path,
                "path": str(target),
                "status": "MISSING",
                "bytes": None,
                "expected_sha256": expected_hex,
                "actual_sha256": None,
            }
        else:
            actual_hex = sha256_file(target)
            size_bytes = target.stat().st_size
            matched = actual_hex == expected_hex
            if matched:
                ok_count += 1
                status = "OK"
            else:
                mismatch_count += 1
                status = "MISMATCH"
            rec = {
                "file": rel_path,
                "path": str(target),
                "status": status,
                "bytes": size_bytes,
                "expected_sha256": expected_hex,
                "actual_sha256": actual_hex,
            }
        results.append(rec)
        by_rel[rel_path] = rec

    report_checks = _check_report_cross_refs(by_rel) if check_reports else []
    report_mismatches = sum(1 for c in report_checks if not c["match"])

    # Never report PASS if zero files were actually verified on disk.
    passed = (
        (ok_count > 0)
        and (mismatch_count == 0)
        and (report_mismatches == 0)
        and (allow_missing or missing_count == 0)
    )
    payload = {
        "schema": "voiceai.verify_checksums/2",
        "sums_file": str(sums_path),
        "model_root": str(model_root),
        "passed": passed,
        "counts": {
            "checked": len(results),
            "ok": ok_count,
            "mismatch": mismatch_count,
            "missing": missing_count,
            "report_cross_checks": len(report_checks),
            "report_mismatches": report_mismatches,
        },
        "files": results,
        "report_cross_checks": report_checks,
    }
    return payload, (0 if passed else 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sums", type=pathlib.Path, default=DEFAULT_SUMS, help="Path to SHA-256 manifest file.")
    p.add_argument(
        "--model-root",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Root directory containing the files listed in --sums (default: current directory).",
    )
    p.add_argument("--allow-missing", action="store_true", help="Allow missing files, provided at least 1 file verifies OK.")
    p.add_argument("--only", action="append", default=None, help="Filter to entries containing substring (repeatable).")
    p.add_argument(
        "--check-reports",
        action="store_true",
        help="Cross-check verified GGUF/safetensors hashes against v15_train_summary.json and steer_v15_report.json.",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON report instead of text summary.")
    args = p.parse_args()

    payload, exit_code = verify_checksums(
        args.sums,
        args.model_root,
        allow_missing=args.allow_missing,
        only_filters=args.only,
        check_reports=args.check_reports,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if payload["passed"] else "FAIL"
        c = payload["counts"]
        print(f"=== Checksum Verification: {status} (ok={c['ok']}, mismatch={c['mismatch']}, missing={c['missing']}) ===")
        if c["ok"] == 0:
            print("  ERROR: zero files verified on disk (cannot pass).")
        for row in payload["files"]:
            sz = f"{row['bytes']:,} B" if row["bytes"] is not None else "n/a"
            sha = row["actual_sha256"][:16] + "..." if row["actual_sha256"] else "MISSING"
            print(f"  {row['status']:8s}  {row['file']:46s}  {sz:>14s}  {sha}")
        if payload["report_cross_checks"]:
            print("Report cross-checks:")
            for chk in payload["report_cross_checks"]:
                tag = "MATCH" if chk["match"] else "MISMATCH"
                print(f"  {tag:8s}  {chk['file']:46s}  vs {chk['source']}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
