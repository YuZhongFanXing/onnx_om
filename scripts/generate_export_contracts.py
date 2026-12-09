#!/usr/bin/env python3
"""Generate the export contract reference directly from executable policies."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from group_policies import POLICIES, describe_contract


def generate():
    """Render all versioned export definitions without reading any model."""
    return (
        json.dumps(
            {
                "generated_from": ["export_contract.py", "group_policies.py"],
                "regenerate": '"$ONNX_PYTHON" scripts/generate_export_contracts.py',
                "check": '"$ONNX_PYTHON" scripts/generate_export_contracts.py --check',
                "contracts": {group: describe_contract(group) for group in POLICIES},
            },
            indent=2,
        )
        + "\n"
    )


def main():
    """Write the contract reference or verify its checked-in snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    destination = ROOT / "docs/export-contracts.json"
    content = generate()
    if args.check:
        if not destination.exists() or destination.read_text() != content:
            parser.exit(1, "Export contracts differ; run scripts/generate_export_contracts.py\n")
    else:
        destination.write_text(content)


if __name__ == "__main__":
    main()
