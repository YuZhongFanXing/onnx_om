#!/usr/bin/env python3
"""Summarize every frozen case, including missing and failed experiments."""

import argparse
import json
from collections import Counter
from pathlib import Path

from validate_experiment import GROUPS, validate


def summarize(catalog, results_root, phase):
    validate(catalog)
    rows = []
    for case in catalog["cases"]:
        path = Path(results_root) / phase / case["id"] / "result.json"
        result = json.loads(path.read_text()) if path.is_file() else {}
        rows.append({"id": case["id"], "group": case["group"],
                     "split": case["split"], "status": result.get("status", "pending"),
                     "compiled": result.get("compiled", False),
                     "board_status": result.get("board_status", "not_run"),
                     "elapsed_seconds": result.get("elapsed_seconds")})
    groups = {}
    for group in GROUPS:
        subset = [row for row in rows if row["group"] == group]
        groups[group] = {"total": len(subset), "compiled": sum(row["compiled"] for row in subset),
                         "board_passed": sum(row["board_status"] == "passed" for row in subset),
                         "statuses": dict(Counter(row["status"] for row in subset))}
    return {"phase": phase, "total": len(rows),
            "compiled": sum(row["compiled"] for row in rows),
            "board_passed": sum(row["board_status"] == "passed" for row in rows),
            "development_compiled": sum(row["compiled"] and row["split"] == "development"
                                        for row in rows),
            "holdout_compiled": sum(row["compiled"] and row["split"] == "holdout"
                                    for row in rows),
            "statuses": dict(Counter(row["status"] for row in rows)),
            "groups": groups, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--phase", choices=("initial", "final"), required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.catalog.read_text()),
                               args.results_root, args.phase), indent=2))


if __name__ == "__main__":
    main()
