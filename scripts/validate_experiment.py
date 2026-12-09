#!/usr/bin/env python3
"""Validate a frozen, balanced public-ONNX experiment catalog."""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse


GROUPS = ("ctc", "parallel-acoustic", "flow-estimator", "hifigan", "vocos",
          "text-encoder")
MAX_BYTES = 2_000_000_000
PREVIOUS_SIX = {
    "2e1f0ff2020b83c0b9ceb9ff01083c178f7c7683c6b673f1ba3ab42443f9f1b5",
    "42f91bbbc2406c307c48f581824b7ee00d70c6fc3fee5322f91b3a821d5079f7",
    "c7d5e06668ad9819df11c49a26dc97852f8b02e4b09ea7830e256e9a79436edf",
    "05cb6a1b8b4716115151a624e945a769bbeb97439bc96fb159fcb11363c8e65b",
    "0fb647bed5347375c4be3fde363857f04ad4ebe751bea475f36cee196fdbdb1a",
    "0e30fbb72fd80e0b757ca7931a889a698887cefb1f7ed92deecbc3c28a4f2c55",
}


def validate(catalog):
    if catalog.get("schema_version") != 1:
        raise ValueError("Expected schema_version 1")
    cases = catalog.get("cases")
    if not isinstance(cases, list) or len(cases) != 30:
        raise ValueError("Catalog must freeze exactly 30 cases")
    balance = Counter((item.get("group"), item.get("split")) for item in cases)
    for group in GROUPS:
        if balance[(group, "development")] != 3 or balance[(group, "holdout")] != 2:
            raise ValueError(f"Group {group} needs 3 development and 2 holdout cases")
    if sum(balance.values()) != 30:
        raise ValueError("Unknown group or split")
    ids, sources = set(), set()
    matrix = json.loads(Path(__file__).with_name("certification-matrix.json").read_text())
    historical = {asset["sha256"] for case in matrix["cases"]
                  for asset in case.get("assets", [])}
    historical.update(PREVIOUS_SIX)
    historical.update(catalog.get("excluded_sha256", []))
    for item in cases:
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError(f"Invalid or duplicate case id: {case_id}")
        ids.add(case_id)
        revision = item.get("revision")
        if not isinstance(revision, str) or len(revision) != 40 or any(
                letter not in "0123456789abcdef" for letter in revision):
            raise ValueError(f"Case {case_id} requires a pinned 40-character revision")
        assets = item.get("assets")
        if not isinstance(assets, list) or not assets or not assets[0].get("path", "").endswith(".onnx"):
            raise ValueError(f"Case {case_id} must start with an ONNX asset")
        total = 0
        for asset in assets:
            url = asset.get("url", "")
            parsed = urlparse(url)
            if parsed.scheme != "https" or revision not in parsed.path:
                raise ValueError(f"Case {case_id} needs a pinned HTTPS asset URL")
            size = asset.get("bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError(f"Case {case_id} needs positive asset sizes")
            total += size
            digest = asset.get("sha256", "")
            if len(digest) != 64 or any(letter not in "0123456789abcdef" for letter in digest):
                raise ValueError(f"Case {case_id} needs SHA256 for every asset")
        if total > MAX_BYTES:
            raise ValueError(f"Case {case_id} exceeds the 2 GB size limit")
        source = assets[0]["sha256"]
        if source in historical:
            raise ValueError(f"Case {case_id} reuses a historical ONNX")
        if source in sources:
            raise ValueError(f"Duplicate ONNX source in case {case_id}")
        sources.add(source)
    return {"cases": 30, "groups": {group: 5 for group in GROUPS},
            "development": 18, "holdout": 12, "max_case_bytes": MAX_BYTES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(json.loads(args.catalog.read_text())), indent=2))


if __name__ == "__main__":
    main()
