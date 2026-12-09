#!/usr/bin/env python3
"""Run pinned ONNX cases through the real ATC and publish only a complete matrix."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph_preparation import inline_functions
from graph_preparation import verify_assets
from group_policies import POLICIES
from model_groups import execute, graph_signature, plan


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_asset(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Asset path escapes asset root: {name}")
    return path


def fetch_assets(case, root, proxy):
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    opener = urllib.request.build_opener(*handlers)
    for asset in case["assets"]:
        path = resolve_asset(root, asset["path"])
        if path.is_file() and sha256(path) == asset["sha256"]:
            continue
        if path.exists():
            raise ValueError(f"Asset hash mismatch: {path}")
        if not asset.get("url"):
            raise FileNotFoundError(f"Missing pinned asset: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = Path(str(path) + ".partial")
        if partial.exists():
            raise FileExistsError(f"Incomplete download exists: {partial}")
        try:
            with opener.open(asset["url"], timeout=120) as source, partial.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if sha256(partial) != asset["sha256"]:
                raise ValueError(f"Downloaded asset hash mismatch: {asset['url']}")
            partial.replace(path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise


def case_environment(case, target):
    """Use each declared compiler configuration without ambient ATC overrides."""
    environment = dict(os.environ)
    for key in ("SOC_VERSION", "ATC_INPUT_FORMAT", "ATC_PRECISION_MODE",
                "ATC_FUSION_SWITCH_FILE", "ATC_HOST_ENV_OS", "ATC_HOST_ENV_CPU"):
        environment.pop(key, None)
    environment.update(case.get("environment", {}))
    environment.update(ATC_HOST_ENV_OS=target["host_os"],
                       ATC_HOST_ENV_CPU=target["host_cpu"], AUTO_FALLBACK="0")
    return environment


def check_toolkit(target):
    home = os.environ.get("ASCEND_TOOLKIT_HOME")
    atc = shutil.which("atc")
    if not home or not atc:
        raise RuntimeError("Source CANN set_env.sh before running the real ATC matrix")
    toolkit = Path(home).absolute()
    if not Path(atc).absolute().is_relative_to(toolkit):
        raise RuntimeError(f"ATC is outside ASCEND_TOOLKIT_HOME: {atc}")
    info = toolkit / f"{platform.machine()}-linux" / "ascend_toolkit_install.info"
    installed = dict(
        line.split("=", 1) for line in info.read_text().splitlines() if "=" in line
    ).get("version")
    if installed != target["cann"]:
        raise RuntimeError(f"Expected CANN {target['cann']}, found {installed or 'unknown'}")


def expected_assets_match(case, report):
    expected = {asset["path"]: asset["sha256"] for asset in case["assets"]}
    actual = {
        str(Path(asset["path"]).relative_to(Path(case["asset_root"]))): asset["sha256"]
        for asset in report["source_assets"]
    }
    if actual != expected:
        raise ValueError(f"ONNX external assets differ from matrix pin: {actual}")


def verify_compilation(output, planned):
    """Bind a real ATC success to this plan, candidate graph, target, and OM."""
    plan_path = Path(str(output) + ".group/plan.json")
    result_path = Path(str(output) + ".group/result.json")
    atc_report_path = Path(str(output) + ".report.json")
    artifact = Path(str(output) + ".om")
    atc_log_path = Path(str(output) + ".atc.log")
    for path in (plan_path, result_path, atc_report_path, artifact, atc_log_path):
        if not path.is_file():
            raise FileNotFoundError(f"ATC evidence is incomplete: {path}")
    recorded = json.loads(plan_path.read_text())
    for key in ("model", "group", "input_shape", "source_assets", "target",
                "compile_environment", "feature_input", "token_input", "primary_output",
                "direct_atc", "compiler_assets"):
        if recorded.get(key) != planned.get(key):
            raise ValueError(f"ATC evidence differs in {key}: {output}")
    if recorded["contract"]["definition_sha256"] != planned["contract"]["definition_sha256"]:
        raise ValueError(f"ATC contract differs: {output}")
    result = json.loads(result_path.read_text())
    atc_report = json.loads(atc_report_path.read_text())
    for key in ("group", "source_assets", "input_shape", "target", "compile_environment",
                "feature_input", "token_input", "primary_output", "direct_atc",
                "compiler_assets"):
        if result.get(key) != planned.get(key, False if key == "direct_atc" else None):
            raise ValueError(f"ATC result differs in {key}: {output}")
    if result.get("contract", {}).get("definition_sha256") != planned["contract"]["definition_sha256"]:
        raise ValueError(f"ATC result contract differs: {output}")
    if result.get("status") != "compiled" or not result.get("compiled"):
        raise ValueError(f"ATC result is not compiled: {output}")
    om_hash = sha256(artifact)
    if result.get("artifact") != {"path": str(artifact), "sha256": om_hash}:
        raise ValueError(f"ATC result OM differs: {output}")
    candidate_assets = result.get("prepared_assets")
    if not isinstance(candidate_assets, list) or not candidate_assets:
        raise ValueError(f"ATC candidate assets are missing: {output}")
    verify_assets(candidate_assets)
    source = candidate_assets[0]["path"]
    if Path(source).suffix != ".onnx":
        raise ValueError(f"ATC candidate graph is not ONNX: {output}")
    if (atc_report.get("status") != "success" or atc_report.get("source") != source
            or atc_report.get("source_sha256") != candidate_assets[0]["sha256"]
            or atc_report.get("source_assets") != candidate_assets
            or atc_report.get("input_shape") != planned["input_shape"]
            or atc_report.get("soc_version") != planned["target"]["soc"]
            or atc_report.get("output") != str(artifact)
            or atc_report.get("output_sha256") != om_hash
            or atc_report.get("auto_fallback") is not False
            or atc_report.get("successful_stage") != "00-original"):
        raise ValueError(f"ATC report differs from plan or candidate: {output}")
    successful = [attempt for attempt in atc_report.get("attempts", [])
                  if attempt.get("status") == "success" and attempt.get("returncode") == 0]
    if len(successful) != 1 or successful[0].get("stage") != "00-original":
        raise ValueError(f"ATC original attempt is not uniquely successful: {output}")
    attempt = successful[0]
    if attempt.get("model") != source:
        raise ValueError(f"ATC attempt used a different candidate graph: {output}")
    command = attempt.get("command", [])
    expected_flags = (
        "--framework=5", f"--model={source}",
        f"--soc_version={planned['target']['soc']}",
        f"--host_env_os={planned['target']['host_os']}",
        f"--host_env_cpu={planned['target']['host_cpu']}",
        f"--input_shape={planned['input_shape']}",
        f"--input_format={planned['compile_environment']['ATC_INPUT_FORMAT']}",
        f"--precision_mode={planned['compile_environment']['ATC_PRECISION_MODE']}",
    )
    if not isinstance(command, list) or any(command.count(flag) != 1 for flag in expected_flags):
        raise ValueError(f"ATC command differs from plan: {output}")
    fusion = planned["compile_environment"].get("ATC_FUSION_SWITCH_FILE")
    if fusion:
        configuration = atc_report.get("initial_fusion_config", {})
        if (configuration.get("source") != fusion
                or configuration.get("sha256") != planned["compiler_assets"][0]["sha256"]
                or f"--fusion_switch_file={configuration.get('path')}" not in command):
            raise ValueError(f"ATC fusion configuration differs: {output}")
    elif atc_report.get("initial_fusion_config"):
        raise ValueError(f"ATC used an undeclared fusion configuration: {output}")
    atc_artifact = Path(attempt.get("atc_artifact", ""))
    if not atc_artifact.is_file() or sha256(atc_artifact) != om_hash:
        raise ValueError(f"ATC original artifact differs from published OM: {output}")
    if "ATC run success" not in Path(attempt["log"]).read_text(errors="replace"):
        raise ValueError(f"ATC success log is missing: {output}")
    log_lines = set(atc_log_path.read_text(errors="replace").splitlines())
    for line in (f"CANN version: {planned['target']['cann']}",
                 f"SoC version: {planned['target']['soc']}",
                 f"Selected input shape: {planned['input_shape']}"):
        if line not in log_lines:
            raise ValueError(f"ATC preflight log differs in {line}: {output}")
    return result, atc_report


def run_case(case, asset_root, output_root, target, proxy):
    case = dict(case, asset_root=str(asset_root))
    fetch_assets(case, asset_root, proxy)
    source = resolve_asset(asset_root, case["model"])
    output = Path(case["existing_output"]).resolve() if case.get("existing_output") \
        else output_root / case["id"]
    environment = case_environment(case, target)
    roles = {key: case.get(key) for key in ("feature_input", "token_input", "primary_output")}
    before = dict(os.environ)
    try:
        os.environ.update(environment)
        check_toolkit(target)
        report = plan(source, group=case["group"], shape=case["input_shape"], output=output,
                      compiler_settings=environment,
                      allow_unproven_shapes=case.get("allow_unproven_shapes", False), **roles)
        if report["target"] != target:
            raise ValueError(f"Planned target differs from matrix target: {case['id']}")
        expected_assets_match(case, report)
        model, _ = inline_functions(onnx.load(str(source), load_external_data=False))
        signature = graph_signature(model, source.parent)
        if not case.get("existing_output"):
            code = execute(report, output)
        else:
            code = 0
    finally:
        os.environ.clear()
        os.environ.update(before)
    if code != 0:
        raise RuntimeError(f"ATC failed with exit {code}; inspect {output}.report.json")
    atc_report_path = Path(str(output) + ".report.json")
    result, atc_report = verify_compilation(output, report)
    successful = next(
        attempt for attempt in atc_report["attempts"] if attempt["status"] == "success"
    )
    if successful["returncode"] != 0:
        raise RuntimeError("ATC successful attempt has a nonzero return code")
    profile = {
        "id": case["id"],
        "group": case["group"],
        "exporter": case["exporter"],
        "exporter_revision": case.get("revision", "local"),
        "contract_sha256": report["contract"]["definition_sha256"],
        "graph_signature": signature,
        "input_shape": report["input_shape"],
        "primary_output": report["primary_output"],
        "target": report["target"],
        "compile_environment": report["compile_environment"],
        "allow_unproven_shapes": bool(report.get("direct_atc")),
        "evidence": [{
            "source_assets": report["source_assets"],
            "om_sha256": result["artifact"]["sha256"],
            "atc_report_sha256": sha256(atc_report_path),
            "atc_returncode": successful["returncode"],
            **({"source_url": case["source_url"]} if case.get("source_url") else {}),
            **({"revision": case["revision"]} if case.get("revision") else {}),
        }],
    }
    role = "token_input" if "token_input" in report else "feature_input"
    profile[role] = report[role]
    return profile, {"id": case["id"], "group": case["group"], "status": "compiled",
                     "reused_evidence": bool(case.get("existing_output")),
                     "graph_signature": signature, "exporter": case["exporter"],
                     "output": str(result["artifact"]["path"]),
                     "om_sha256": result["artifact"]["sha256"]}


def coverage(rows, minimum):
    by_group = defaultdict(list)
    for row in rows:
        if row["status"] == "compiled":
            by_group[row["group"]].append(row)
    return {
        group: {
            "structures": len({row["graph_signature"] for row in by_group[group]}),
            "exporters": len({row["exporter"] for row in by_group[group]}),
            "complete": len({row["graph_signature"] for row in by_group[group]}) >= minimum
            and len({row["exporter"] for row in by_group[group]}) >= minimum,
        }
        for group in POLICIES
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--profiles-out", type=Path, default=ROOT / "certified-profiles.json")
    parser.add_argument("--proxy", help="HTTP(S) proxy for pinned public assets")
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    if matrix.get("schema_version") != 1 or not isinstance(matrix.get("cases"), list):
        parser.error("Matrix requires schema_version 1 and a cases list")
    target = matrix["target"]
    check_toolkit(target)
    asset_root = args.assets_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows, profiles = [], []
    ids = [case["id"] for case in matrix["cases"]]
    if len(ids) != len(set(ids)):
        parser.error("Matrix case IDs must be unique")
    for case in matrix["cases"]:
        if case["group"] not in POLICIES:
            parser.error(f"Unknown matrix group: {case['group']}")
        try:
            profile, row = run_case(case, asset_root, output_root, target, args.proxy)
            profiles.append(profile)
            rows.append(row)
        except Exception as exc:
            rows.append({"id": case["id"], "group": case["group"], "status": "failed",
                         "error": f"{type(exc).__name__}: {exc}"})
    minimum = matrix.get("min_structures_per_group", 2)
    if minimum < 2:
        parser.error("At least two independent structures per group are required")
    status = coverage(rows, minimum)
    complete = len(rows) == len(matrix["cases"]) and all(
        row["status"] == "compiled" for row in rows
    ) and all(item["complete"] for item in status.values())
    summary = {"complete": complete, "target": target, "coverage": status, "cases": rows}
    (output_root / "matrix-result.json").write_text(json.dumps(summary, indent=2) + "\n")
    if complete:
        payload = {"schema_version": 1, "profiles": profiles}
        destination = args.profiles_out.resolve()
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(destination)
    print(json.dumps(summary, indent=2))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
