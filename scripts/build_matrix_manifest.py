#!/usr/bin/env python3
"""Build a pinned certification matrix from completed real ATC evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def require_equal(actual, expected, label, prefix):
    if actual != expected:
        raise ValueError(f"{prefix}: {label} differs ({actual!r} != {expected!r})")


def verify_evidence(prefix, plan, target):
    result = read_json(Path(str(prefix) + ".group/result.json"))
    atc = read_json(Path(str(prefix) + ".report.json"))
    artifact = Path(str(prefix) + ".om")
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    require_equal(plan.get("target"), target, "target", prefix)
    require_equal(result.get("target"), target, "result target", prefix)
    for field in ("group", "input_shape", "source_assets"):
        require_equal(result.get(field), plan.get(field), f"result {field}", prefix)
    atc_assets = result.get("prepared_assets") or plan["source_assets"]
    require_equal(atc.get("source_assets"), atc_assets, "ATC input assets", prefix)
    if result.get("status") != "compiled" or result.get("compiled") is not True:
        raise ValueError(f"{prefix}: group result is not compiled")
    if atc.get("status") != "success":
        raise ValueError(f"{prefix}: ATC report is not successful")
    artifact_hash = sha256(artifact)
    require_equal(result.get("artifact", {}).get("sha256"), artifact_hash,
                  "OM hash in group result", prefix)
    if atc.get("output_sha256"):
        require_equal(atc["output_sha256"], artifact_hash, "OM hash in ATC report", prefix)
    attempts = [attempt for attempt in atc.get("attempts", [])
                if attempt.get("status") == "success" and attempt.get("returncode") == 0]
    if not attempts:
        raise ValueError(f"{prefix}: no successful ATC attempt with exit code 0")
    attempt = attempts[-1]
    command = attempt.get("command", [])
    for flag in (f"--soc_version={target['soc']}",
                 f"--host_env_os={target['host_os']}",
                 f"--host_env_cpu={target['host_cpu']}"):
        if flag not in command:
            raise ValueError(f"{prefix}: successful ATC command lacks {flag}")
    log = Path(attempt["log"])
    if not log.is_file() or "ATC run success" not in log.read_text(errors="replace"):
        raise ValueError(f"{prefix}: successful ATC log is missing")


def pinned_assets(plan, asset_root, asset_urls):
    assets = []
    for source in plan.get("source_assets", []):
        path = Path(source["path"]).resolve()
        if not path.is_relative_to(asset_root):
            raise ValueError(f"Source asset is outside {asset_root}: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        require_equal(sha256(path), source["sha256"], "source asset hash", path)
        relative = str(path.relative_to(asset_root))
        asset = {"path": relative, "sha256": source["sha256"]}
        if relative in asset_urls:
            asset["url"] = asset_urls[relative]
        assets.append(asset)
    if not assets:
        raise ValueError("Plan has no source assets")
    model = Path(plan["model"]).resolve()
    if str(model.relative_to(asset_root)) not in {asset["path"] for asset in assets}:
        raise ValueError(f"Model is missing from source assets: {model}")
    unknown_urls = set(asset_urls) - {asset["path"] for asset in assets}
    if unknown_urls:
        raise ValueError(f"Asset URLs do not name plan assets: {sorted(unknown_urls)}")
    return assets, str(model.relative_to(asset_root))


def make_case(declaration, target, asset_root):
    prefix_name = Path(declaration["existing_output"])
    prefix = (asset_root / prefix_name).resolve() if not prefix_name.is_absolute() \
        else prefix_name.resolve()
    plan = read_json(Path(str(prefix) + ".group/plan.json"))
    verify_evidence(prefix, plan, target)
    assets, model = pinned_assets(plan, asset_root, declaration.get("asset_urls", {}))
    for field in ("id", "exporter", "revision"):
        if not isinstance(declaration.get(field), str) or not declaration[field].strip():
            raise ValueError(f"{prefix}: declaration requires a nonempty {field}")
    case = {
        "id": declaration["id"],
        "group": plan["group"],
        "exporter": declaration["exporter"],
        "revision": declaration["revision"],
        "model": model,
        "input_shape": plan["input_shape"],
        "primary_output": plan["primary_output"],
        "assets": assets,
        "environment": plan["compile_environment"],
        "allow_unproven_shapes": bool(plan.get("direct_atc")),
        "existing_output": str(prefix),
    }
    for role in ("feature_input", "token_input"):
        if role in plan:
            case[role] = plan[role]
    if "source_url" in declaration:
        case["source_url"] = declaration["source_url"]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declarations", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--portable-output", type=Path,
                        help="Also write a matrix that recompiles instead of reusing evidence")
    args = parser.parse_args()
    declarations = read_json(args.declarations)
    if declarations.get("schema_version") != 1 or not declarations.get("cases"):
        parser.error("Declarations require schema_version 1 and nonempty cases")
    target = declarations["target"]
    if set(target) != {"soc", "cann", "host_os", "host_cpu"}:
        parser.error("Target requires soc, cann, host_os, and host_cpu")
    asset_root = args.assets_root.resolve()
    cases = [make_case(item, target, asset_root) for item in declarations["cases"]]
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        parser.error("Case IDs must be unique")
    matrix = {"schema_version": 1, "target": target,
              "min_structures_per_group": 2, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(args.output) + ".tmp")
    temporary.write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, args.output)
    print(f"Verified {len(cases)} successful ATC cases; wrote {args.output}")
    if args.portable_output:
        portable = dict(matrix, cases=[{key: value for key, value in case.items()
                                        if key != "existing_output"} for case in cases])
        args.portable_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(str(args.portable_output) + ".tmp")
        temporary.write_text(json.dumps(portable, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, args.portable_output)
        print(f"Wrote portable recompilation matrix: {args.portable_output}")


if __name__ == "__main__":
    main()
