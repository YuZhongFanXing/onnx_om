#!/usr/bin/env python3
"""Plan model-group conversions; compilation requires an explicit --compile flag."""

import argparse
import copy
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import onnx
from certified_profiles import check_installed_cann, load_profile
from compiler_options import component_environment
from export_contract import FLOAT_TYPES, INTEGER_TYPES, ContractViolation
from google.protobuf.message import DecodeError
from graph_preparation import (
    inline_functions,
    materialize,
    prune_unreachable,
    sha256,
    source_assets,
    specialize,
    validate_dropout_mode,
    verify_assets,
)
from group_policies import (
    POLICIES,
    describe_contract,
    input_role,
    select_tensor,
    validate_component,
    validate_prepared_interface,
    validate_tensor_types,
)
from inspect_onnx import validate_input_shape
from model_recognition import matcha_history, matcha_options, recognize
from sensevoice.adapt import QUANT
from sensevoice.adapt import input_shape as sensevoice_input_shape

ROOT = Path(__file__).resolve().parent
PROFILES = ROOT / "model-groups.json"
SHAPE_ATC_GROUPS = {"ctc", "ctc-waveform", "parallel-acoustic", "flow-estimator",
                    "matcha-estimator", "hifigan", "text-encoder"}
SHAPE_RETRY_CODES = {"OUTPUT_SHAPE_UNPROVEN", "INTERNAL_SHAPE_UNPROVEN"}


def interface(values):
    """Describe tensor interfaces without loading external weights."""
    return [
        {
            "name": value.name,
            "type": value.type.tensor_type.elem_type,
            "dimensions": [
                d.dim_value if d.HasField("dim_value") else None
                for d in value.type.tensor_type.shape.dim
            ],
        }
        for value in values
    ]


def graph_signature(model, base_dir=""):
    """Hash connectivity and constants while excluding floating initializer values.

    Internal tensor names are canonicalized; public interface names remain part
    of the contract. Integer initializers and Constant attributes remain in the
    hash because they can control shapes, indexing and quantization.
    """
    names = {"": ""}

    def name(value):
        if value not in names:
            names[value] = str(len(names))
        return names[value]

    inputs = [
        v for v in model.graph.input if v.name not in {w.name for w in model.graph.initializer}
    ]
    for value in inputs:
        name(value.name)
    weights = []
    float_types = {
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.DOUBLE,
        onnx.TensorProto.BFLOAT16,
    }
    for value in model.graph.initializer:
        row = [name(value.name), value.data_type, list(value.dims)]
        if value.data_type not in float_types:
            # Integer constants require their actual contents, including external data.
            row.append(
                hashlib.sha256(
                    onnx.numpy_helper.to_array(value, base_dir=str(base_dir)).tobytes()
                ).hexdigest()
            )
        weights.append(row)
    nodes = []
    for node in model.graph.node:
        attributes = []
        for attr in sorted(node.attribute, key=lambda a: a.name):
            attributes.append([attr.name, hashlib.sha256(attr.SerializeToString()).hexdigest()])
        nodes.append(
            [
                node.domain,
                node.op_type,
                [name(v) for v in node.input],
                [name(v) for v in node.output],
                attributes,
            ]
        )
    payload = {
        "inputs": interface(inputs),
        "outputs": interface(model.graph.output),
        "output_connections": [name(v.name) for v in model.graph.output],
        "ir_version": model.ir_version,
        "weights": weights,
        "nodes": nodes,
        "opsets": sorted((v.domain, v.version) for v in model.opset_import),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def nested_nodes(graph):
    """Traverse operators including nested control-flow graphs."""
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from nested_nodes(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    yield from nested_nodes(subgraph)


def resolve_shape(inputs, shape):
    """Use all static dimensions or validate an explicit complete shape."""
    if not shape:
        validate_input_shape(inputs, "")
        shape = ";".join(
            v.name + ":" + ",".join(str(d.dim_value) for d in v.type.tensor_type.shape.dim)
            for v in inputs
            if v.type.tensor_type.shape.dim
        )
    validate_input_shape(inputs, shape)
    return (
        ";".join(
            name + ":" + ",".join(str(int(size)) for size in dimensions.split(","))
            for name, dimensions in (entry.strip().split(":", 1) for entry in shape.split(";"))
        )
        if shape
        else ""
    )


def plan(
    model_path,
    group="auto",
    shape=None,
    frames=None,
    output=None,
    profiles=None,
    feature_input=None,
    primary_output=None,
    token_input=None,
    matcha_recipe=None,
    compiler_settings=None,
    allow_unproven_shapes=False,
    profile_id=None,
    certified_profiles=None,
):
    """Return a read-only plan for a reference graph or declared graph component."""
    certified = load_profile(profile_id, certified_profiles) if profile_id is not None else None
    if certified is not None:
        if certified["group"] not in POLICIES or group not in ("auto", certified["group"]):
            raise ContractViolation("UNSUPPORTED_PROFILE", "Profile does not match the selected group")
        group = certified["group"]
        for option, key in (("input shape", "input_shape"), ("feature input", "feature_input"),
                            ("token input", "token_input"), ("primary output", "primary_output")):
            supplied = {"input_shape": shape, "feature_input": feature_input,
                        "token_input": token_input, "primary_output": primary_output}[key]
            if supplied is not None and supplied != certified.get(key):
                raise ContractViolation("UNSUPPORTED_PROFILE", f"Profile {option} mismatch")
        shape = certified["input_shape"]
        feature_input = certified.get("feature_input")
        token_input = certified.get("token_input")
        primary_output = certified["primary_output"]
        if allow_unproven_shapes and not certified.get("allow_unproven_shapes", False):
            raise ContractViolation("UNSUPPORTED_PROFILE", "Profile does not allow unproven shapes")
        allow_unproven_shapes = certified.get("allow_unproven_shapes", False)
        if compiler_settings is not None and component_environment(compiler_settings) != certified["compile_environment"]:
            raise ContractViolation("UNSUPPORTED_PROFILE", "Profile compiler settings mismatch")
        compiler_settings = certified["compile_environment"]
    if group not in {"auto", "sensevoice", *POLICIES}:
        raise ValueError(f"Unknown model group: {group}")
    if allow_unproven_shapes and group not in {"auto", *SHAPE_ATC_GROUPS}:
        raise ValueError("--allow-unproven-shapes is unavailable for this group")
    input_role(group, feature_input, token_input)
    model_path = Path(model_path).resolve()
    if model_path.suffix != ".onnx":
        raise ValueError("An existing .onnx file is required")
    if output is not None and str(output).endswith(".om"):
        raise ValueError("Output prefix must not include .om")
    model = onnx.load(str(model_path), load_external_data=False)
    onnx.checker.check_model(str(model_path))
    assets = source_assets(model_path, model)
    model, inlined = inline_functions(model)
    initializers = {v.name for v in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in initializers]
    names = {v.name for v in inputs}
    metadata = {p.key: p.value for p in model.metadata_props}
    recognition = recognize(model)
    if group == "auto" and recognition["candidates"] == ["matcha-full"]:
        if any(v is not None for v in (shape, frames, feature_input, primary_output, token_input)):
            raise ValueError(
                "Full Matcha uses the recorded recipe; do not override component roles or shapes"
            )
        options = matcha_options(ROOT, matcha_recipe)
        if sha256(model_path) != matcha_history(options):
            raise ContractViolation(
                "ADAPTER_SOURCE",
                "Full Matcha recognized, but source differs from the available recipe",
            )
        command = [
            sys.executable,
            str(ROOT / "model_groups.py"),
            str(model_path),
            "--output",
            str(output or model_path.with_suffix("")),
        ]
        for key, value in options.items():
            command += ["--matcha-" + key.replace("_", "-"), value]
        return dict(
            model=str(model_path),
            source_assets=assets,
            group="matcha-full",
            recognition=recognition,
            selection="adapter",
            status="requires_adapter_validation",
            input_shape="recipe-defined",
            target={"soc": "Ascend310B1", "cann": "8.0.0"},
            matcha_recipe=options,
            compiled=False,
            numerical_equivalence_checked=False,
            performance_verified=False,
            conversion_command=shlex.join(command + ["--compile"]),
        )
    if group == "auto" and recognition["auto_group"]:
        group = recognition["auto_group"]
        if feature_input is None:
            feature_input = recognition.get("feature_input")
    if group == "hifigan" and certified is None:
        from scripts.pcm_output import analyze as analyze_pcm_output

        pcm = analyze_pcm_output(model)
        if pcm is not None:
            if primary_output is not None and primary_output != pcm["source_output"]:
                raise ContractViolation("INTERFACE_ROLE", "Selected output differs from the PCM waveform")
            feature = select_tensor(inputs, feature_input, FLOAT_TYPES, (3, 4), "feature input")
            try:
                resolved = resolve_shape(inputs, shape)
            except ValueError as exc:
                raise ContractViolation("INPUT_SHAPE", str(exc)) from exc
            settings = component_environment(os.environ if compiler_settings is None
                                             else compiler_settings)
            target = {"soc": settings.get("SOC_VERSION", "Ascend310B1"), "cann": "8.0.0"}
            if "ATC_HOST_ENV_OS" in settings:
                target.update(host_os=settings["ATC_HOST_ENV_OS"],
                              host_cpu=settings["ATC_HOST_ENV_CPU"])
            prefix = ["env", *(f"{key}={value}" for key, value in settings.items())]
            command = [sys.executable, str(ROOT / "model_groups.py"), str(model_path),
                       "--group", "hifigan", "--output", str(output or model_path.with_suffix("")),
                       "--input-shape", resolved, "--feature-input", feature.name,
                       "--primary-output", pcm["source_output"]]
            return dict(model=str(model_path), source_assets=assets, group="hifigan",
                        recognition=recognition, selection="pcm_output_adapter",
                        status="requires_adapter_validation", input_shape=resolved,
                        feature_input=feature.name, primary_output=pcm["source_output"],
                        output_adapter=pcm, target=target, compile_environment=settings,
                        compiled=False, numerical_equivalence_checked=False,
                        performance_verified=False,
                        conversion_command=shlex.join(prefix + command + ["--compile"]))
    signatures = [
        {"x", "x_length", "language", "text_norm"},
        {"speech", "speech_lengths", "language", "textnorm"},
        {"x", "prompt"},
    ]
    is_sensevoice = names in signatures and metadata.get("model_type") == "sense_voice_ctc"
    adapter = group == "sensevoice" or (group == "auto" and is_sensevoice)
    fingerprint = None
    if not adapter and (certified is not None or group in ("auto", "matcha-estimator", "vocos")):
        fingerprint = graph_signature(model, model_path.parent)
    if certified is not None:
        if fingerprint != certified["graph_signature"]:
            raise ContractViolation("UNSUPPORTED_PROFILE", "Model graph differs from the certified export structure")
        if describe_contract(group)["definition_sha256"] != certified["contract_sha256"]:
            raise ContractViolation("UNSUPPORTED_PROFILE", "Profile export contract has changed")
    removed = {} if adapter else prune_unreachable(model)
    nodes = list(nested_nodes(model.graph))
    report = {
        "recognition": recognition,
        "model": str(model_path),
        "source_assets": assets,
        "inputs": interface(inputs),
        "outputs": interface(model.graph.output),
        "operators": dict(Counter(f"{v.domain or 'ai.onnx'}::{v.op_type}" for v in nodes)),
        "compiled": False,
        "numerical_equivalence_checked": False,
        "performance_verified": False,
        "target": {"soc": "Ascend310B1", "cann": "8.0.0"},
    }
    if model.functions or any(n.domain not in ("", "ai.onnx") for n in nodes):
        raise ContractViolation(
            "OPERATOR_DOMAIN",
            "Model-local functions or custom-domain operators require a dedicated review",
        )
    if any(
        a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for n in nodes
        for a in n.attribute
    ):
        raise ContractViolation(
            "CONTROL_FLOW", "Control-flow subgraphs are outside the selected model groups"
        )
    if adapter:
        if not is_sensevoice:
            raise ValueError("SenseVoice requires a known interface and sense_voice_ctc metadata")
        if shape is not None or feature_input is not None or primary_output is not None:
            raise ValueError(
                "Use --frames for SenseVoice; its interface is resolved by the adapter"
            )
        feature = next(v for v in inputs if v.name in ("x", "speech"))
        dims = feature.type.tensor_type.shape.dim
        if len(dims) != 3:
            raise ValueError("SenseVoice features must have rank 3")
        selected_frames = frames if frames is not None else (dims[1].dim_value or 256)
        if selected_frames <= 0:
            raise ValueError("--frames must be positive")
        resolved, _ = sensevoice_input_shape(model, selected_frames)
        report.update(
            group="sensevoice",
            input_shape=resolved,
            frames=selected_frames,
            selection="adapter",
            status="requires_adapter_validation",
            detail="Quantization and mask eligibility are checked during model preparation",
        )
    else:
        if frames is not None:
            raise ValueError("--frames is only supported for SenseVoice")
        quantized = sorted({n.op_type for n in nodes if n.op_type in QUANT})
        if quantized:
            raise ContractViolation(
                "QUANTIZATION", f"Quantized operators require a dedicated adapter: {quantized}"
            )
        random = sorted(
            {
                n.op_type
                for n in nodes
                if n.op_type.startswith("Random") or n.op_type in {"Multinomial", "Bernoulli"}
            }
        )
        if random:
            raise ContractViolation(
                "RANDOMNESS", f"Export random sampling as external inputs first: {random}"
            )
        validate_dropout_mode(model, model_path.parent)
        reference = None
        if fingerprint is not None:
            if profiles is None:
                profiles = json.loads(PROFILES.read_text())["profiles"]
            reference = next(
                (
                    profile
                    for profile in profiles
                    if profile["graph_signature"] == fingerprint
                    and group in ("auto", profile["group"])
                    and all(
                        metadata.get(key) == value
                        for key, value in profile.get("required_metadata", {}).items()
                    )
                ),
                None,
            )
        if reference is None and group == "auto":
            raise ContractViolation(
                "GROUP_REQUIRED",
                "No reference structure matches; outside automatic recognition. "
                "Use --group for a declared component, with its actual input shape. "
                + "Recognition: "
                + json.dumps(recognition),
            )
        selected_group = reference["group"] if reference else group
        if reference:
            recognition.update(
                graph_kind="component", candidates=[selected_group], auto_group=selected_group
            )
            recognition["evidence"].append("Registered graph structure matched")
        validate_tensor_types(model, inputs)
        try:
            resolved = resolve_shape(
                inputs, reference["input_shape"] if reference and shape is None else shape
            )
        except ValueError as exc:
            code = "UNSUPPORTED_PROFILE" if certified is not None else "INPUT_SHAPE"
            raise ContractViolation(code, str(exc)) from exc
        if certified is not None and resolved != certified["input_shape"]:
            raise ContractViolation("UNSUPPORTED_PROFILE", "Model input dimensions differ from the certified profile")
        original_outputs = [copy.deepcopy(value) for value in model.graph.output]
        try:
            prepared, preparation = specialize(model, resolved, model_path.parent)
        except ContractViolation as exc:
            if (not allow_unproven_shapes or exc.code not in SHAPE_RETRY_CODES
                    or selected_group not in SHAPE_ATC_GROUPS):
                raise
            if selected_group in {"ctc", "ctc-waveform"}:
                input_tensor = select_tensor(inputs, feature_input, FLOAT_TYPES,
                                             (2,) if selected_group == "ctc-waveform" else (3,),
                                             "feature input")
                role = "feature_input"
            elif selected_group == "text-encoder":
                input_tensor = select_tensor(inputs, token_input, INTEGER_TYPES, (2,), "token input")
                role = "token_input"
            else:
                candidates = [
                    value for value in inputs
                    if (value.type.tensor_type.elem_type in FLOAT_TYPES
                        and len(value.type.tensor_type.shape.dim) == 3)
                    or (value.type.tensor_type.elem_type in INTEGER_TYPES
                        and len(value.type.tensor_type.shape.dim) == 2)
                ]
                input_tensor = select_tensor(candidates, feature_input, FLOAT_TYPES | INTEGER_TYPES,
                                             (2, 3), "feature/token input")
                role = "feature_input"
            output_tensor = select_tensor(original_outputs, primary_output, FLOAT_TYPES,
                                          POLICIES[selected_group].output_ranks,
                                          "primary output")
            shapes = dict(entry.split(":", 1) for entry in resolved.split(";"))
            selected_dims = [int(value) for value in shapes[input_tensor.name].split(",")]
            if selected_dims[0] != 1:
                raise ContractViolation("INPUT_SHAPE", f"{selected_group} requires batch 1")
            if selected_group == "text-encoder":
                output_dims = output_tensor.type.tensor_type.shape.dim
                for index, expected in ((0, 1), (1, selected_dims[1])):
                    if output_dims[index].HasField("dim_value") and output_dims[index].dim_value != expected:
                        raise ContractViolation("OUTPUT_RELATION", "Text output batch/token length differs from input")
            else:
                output_batch = output_tensor.type.tensor_type.shape.dim[0]
                if output_batch.HasField("dim_value") and output_batch.dim_value != 1:
                    raise ContractViolation("OUTPUT_RELATION", "Output batch differs from input")
            if selected_group in {"flow-estimator", "matcha-estimator"}:
                output_dims = output_tensor.type.tensor_type.shape.dim
                if (len(output_dims) != len(selected_dims)
                        or any(not dim.HasField("dim_value") or dim.dim_value != size
                               for dim, size in zip(output_dims, selected_dims))):
                    raise ContractViolation(
                        "OUTPUT_RELATION",
                        "Direct ATC flow retry requires a fixed output shape equal to the state input",
                    )
            component = {role: input_tensor.name, "primary_output": output_tensor.name,
                         "runtime_boundary": POLICIES[selected_group].runtime_boundary}
            preparation = {"skipped": "ATC validates the original ONNX graph",
                           "strict_rejection": {"code": exc.code, "message": str(exc)}}
            report["direct_atc"] = True
            report["output_shape_proven"] = False
        else:
            prepared_weights = {value.name for value in prepared.graph.initializer}
            component = validate_component(
                prepared,
                [value for value in prepared.graph.input if value.name not in prepared_weights],
                selected_group,
                feature_input if feature_input is not None else (reference or {}).get("feature_input"),
                primary_output
                if primary_output is not None
                else (reference or {}).get("primary_output"),
                token_input=token_input,
            )
            validate_prepared_interface(prepared, selected_group, component)
            report["output_shape_proven"] = True
        report.update(
            component,
            group=selected_group,
            selection="certified_profile" if certified is not None else
            ("reference" if reference else "declared_component"),
            status="matches_reference_structure" if reference else "requires_atc_validation",
            detail="Output shape proof deferred to ATC" if report.get("direct_atc")
            else "Export contract checks do not establish architecture, ATC compatibility or speedup",
            contract=describe_contract(selected_group),
            preparation_environment={"onnx_version": onnx.__version__},
        )
        if reference:
            report.update(reference=reference["reference"], graph_signature=fingerprint)
        preparation["inline_local_functions"] = inlined
        preparation["remove_unreachable_operators"] = removed
        compiler_environment = component_environment(
            os.environ if compiler_settings is None else compiler_settings
        )
        report["target"]["soc"] = compiler_environment.get("SOC_VERSION", "Ascend310B1")
        if "ATC_HOST_ENV_OS" in compiler_environment:
            report["target"]["host_os"] = compiler_environment["ATC_HOST_ENV_OS"]
            report["target"]["host_cpu"] = compiler_environment["ATC_HOST_ENV_CPU"]
        if certified is not None:
            if report["target"] != certified["target"] or compiler_environment != certified["compile_environment"]:
                raise ContractViolation("UNSUPPORTED_PROFILE", "Profile target or ATC settings mismatch")
            digest = hashlib.sha256(json.dumps(certified, sort_keys=True).encode()).hexdigest()
            report["certified_profile"] = {
                "id": certified["id"], "exporter": certified["exporter"],
                "exporter_revision": certified["exporter_revision"],
                "definition_sha256": digest,
                "evidence_count": len(certified["evidence"]),
                "status": "requires_atc_validation",
            }
        compiler_assets = []
        if "ATC_FUSION_SWITCH_FILE" in compiler_environment:
            fusion = compiler_environment["ATC_FUSION_SWITCH_FILE"]
            compiler_assets.append({"path": fusion, "sha256": sha256(fusion)})
        report.update(
            input_shape=resolved,
            preparation=preparation,
            compile_environment=compiler_environment,
            compiler_assets=compiler_assets,
        )
    command = [
        sys.executable,
        str(ROOT / "model_groups.py"),
        str(model_path),
        "--group",
        report["group"],
        "--output",
        str(output or model_path.with_suffix("")),
    ]
    if certified is not None:
        command += ["--profile", certified["id"]]
    if report["group"] == "sensevoice":
        command += ["--frames", str(report["frames"])]
    else:
        command += ["--input-shape", report["input_shape"]]
        if report.get("direct_atc"):
            command += ["--allow-unproven-shapes"]
        role = "token_input" if "token_input" in report else "feature_input"
        if report["selection"] == "declared_component" or role in report:
            command += [
                "--" + role.replace("_", "-"),
                report[role],
                "--primary-output",
                report["primary_output"],
            ]
    prefix = (
        ["env", *(f"{key}={value}" for key, value in report["compile_environment"].items())]
        if "compile_environment" in report
        else []
    )
    report["conversion_command"] = shlex.join(prefix + command + ["--compile"])
    return report


def execute(report, output, compile_model=True):
    """Prepare an isolated candidate and record the actual compiler outcome."""
    output = Path(output).resolve()
    for suffix in (".om", ".postprocess.json", ".atc.log", ".work", ".report.json", ".sensevoice", ".group"):
        if Path(str(output) + suffix).exists():
            raise FileExistsError(f"Output artifacts already exist: {output}{suffix}")
    verify_assets(report["source_assets"])
    verify_assets(report.get("compiler_assets", []))
    directory = Path(str(output) + ".group")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    result = {
        "group": report["group"],
        "source_assets": report["source_assets"],
        "input_shape": report["input_shape"],
        "target": report["target"],
        "certified_profile": copy.deepcopy(report.get("certified_profile")),
        "output_shape_proven": report.get("output_shape_proven"),
        "direct_atc": report.get("direct_atc", False),
        "status": "preparing",
        "compiled": False,
        "numerical_equivalence_checked": False,
        "performance_verified": False,
    }
    if "contract" in report:
        result["contract"] = report["contract"]
        result["preparation_environment"] = report["preparation_environment"]
        result["compile_environment"] = report["compile_environment"]
        result["compiler_assets"] = report["compiler_assets"]
        for key in ("token_input", "feature_input", "primary_output", "runtime_boundary"):
            if key in report:
                result[key] = report[key]
    result_path = directory / "result.json"
    started = time.monotonic()
    try:
        env = dict(os.environ, ONNX_PYTHON=sys.executable)
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("TE_PARALLEL_COMPILER", "2")
        if report.get("output_adapter"):
            from scripts.pcm_output import split

            candidate = directory / "pcm-float.onnx"
            adapter = split(report["model"], candidate)
            if adapter["float_output"] != report["output_adapter"]["float_output"]:
                raise RuntimeError("PCM boundary changed since planning")
            adapter_path = directory / "pcm-output.json"
            adapter_path.write_text(json.dumps(adapter, indent=2) + "\n")
            runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
            parity_command = [runtime_python, str(ROOT / "scripts/check_pcm_parity.py"),
                              report["model"], str(candidate), str(adapter_path),
                              "--input-shape", report["input_shape"]]
            checked = subprocess.run(parity_command, capture_output=True, text=True,
                                     timeout=180, check=False)
            (directory / "pcm-parity.log").write_text(checked.stdout + checked.stderr)
            result["output_adapter"] = adapter
            if checked.returncode:
                result.update(status="failed", parity_returncode=checked.returncode)
                return checked.returncode if checked.returncode > 0 else 1
            parity = json.loads(checked.stdout)
            if parity["status"] != "passed":
                result.update(status="failed", parity=parity)
                return 1
            result.update(parity=parity, numerical_equivalence_checked=True,
                          numerical_equivalence_scope="source_and_extracted_onnx_cpu")
            verify_assets(report["source_assets"])
            child_output = directory / "pcm-float"
            child = plan(candidate, group="hifigan", shape=report["input_shape"],
                         output=child_output, feature_input=report["feature_input"],
                         primary_output=adapter["float_output"],
                         compiler_settings=report["compile_environment"],
                         allow_unproven_shapes=True)
            code = execute(child, child_output, compile_model=compile_model)
            child_result = json.loads((directory / "pcm-float.group/result.json").read_text())
            result.update(status=child_result["status"], component_result=child_result)
            if code == 0 and compile_model:
                artifact = Path(str(output) + ".om")
                postprocess = Path(str(output) + ".postprocess.json")
                staged = directory / "publish.postprocess.json"
                staged.write_text(json.dumps({key: adapter[key] for key in
                                              ("source_output", "float_output", "scale", "cast")},
                                             indent=2) + "\n")
                try:
                    os.link(staged, postprocess)
                    os.link(Path(str(child_output) + ".om"), artifact)
                except BaseException:
                    artifact.unlink(missing_ok=True)
                    postprocess.unlink(missing_ok=True)
                    raise
                result["artifact"] = {"path": str(artifact), "sha256": sha256(artifact)}
                result["postprocess"] = {"path": str(postprocess),
                                         "sha256": sha256(postprocess)}
                result["compiled"] = True
            return code
        if report.get("quantization_adapter"):
            from scripts.lower_integer_matmul import lower
            import shutil

            candidate = directory / "quantization-lowered.onnx"
            result["quantization_adapter"] = lower(report["model"], candidate)
            runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
            parity_command = [runtime_python, str(ROOT / "scripts/check_rewrite_parity.py"),
                              report["model"], str(candidate), "--input-shape",
                              report["input_shape"]]
            checked = subprocess.run(parity_command, capture_output=True, text=True,
                                     timeout=180, check=False)
            (directory / "quantization-parity.log").write_text(checked.stdout + checked.stderr)
            if checked.returncode:
                result.update(status="failed", parity_returncode=checked.returncode)
                return checked.returncode if checked.returncode > 0 else 1
            parity = json.loads(checked.stdout)
            if parity["status"] != "passed":
                result.update(status="failed", parity=parity)
                return 1
            result.update(parity=parity, numerical_equivalence_checked=True)
            verify_assets(report["source_assets"])
            child_output = directory / "quantization-lowered"
            child = plan(candidate, group=report["group"], shape=report["input_shape"],
                         output=child_output, token_input=report.get("token_input"),
                         primary_output=report.get("primary_output"),
                         compiler_settings=report["compile_environment"],
                         allow_unproven_shapes=report.get("direct_atc", False))
            code = execute(child, child_output, compile_model=compile_model)
            child_result = json.loads((directory / "quantization-lowered.group/result.json").read_text())
            result.update(status=child_result["status"], compiled=child_result["compiled"],
                          component_result=child_result)
            if code == 0 and compile_model:
                artifact = Path(str(output) + ".om")
                shutil.copyfile(Path(str(child_output) + ".om"), artifact)
                result["artifact"] = {"path": str(artifact), "sha256": sha256(artifact)}
            return code
        if report["group"] == "matcha-full":
            options = report["matcha_recipe"]
            recovered = directory / "adapter"
            command = [
                sys.executable,
                str(ROOT / "scripts/recover_matcha_reference.py"),
                "--source",
                report["model"],
                "--output",
                str(recovered),
                "--history-log",
                str(Path(options["legacy_root"]) / "results/matcha_bilingual_npu/export.log"),
            ]
            for key, value in options.items():
                command += ["--" + key.replace("_", "-"), value]
            subprocess.run(command, env=env, check=True)
            verify_assets(report["source_assets"])
            recovery = json.loads((recovered / "recovery.json").read_text())
            selected = dict(
                os.environ,
                ATC_PRECISION_MODE=recovery["precision_mode"],
                ATC_FUSION_SWITCH_FILE=recovery["fusion_switch_file"],
            )
            component = plan(
                recovery["mixed_model"],
                group="flow-estimator",
                feature_input="state",
                primary_output="velocity",
                compiler_settings=selected,
            )
            code = execute(component, directory / "estimator", compile_model=compile_model)
            child = json.loads((directory / "estimator.group/result.json").read_text())
            result.update(
                status=child["status"],
                compiled=child["compiled"],
                component_result=child,
                recognition=report["recognition"],
                recovery_report=str(recovered / "recovery.json"),
            )
            if code == 0 and compile_model:
                import shutil

                shutil.copyfile(directory / "estimator.om", Path(str(output) + ".om"))
                result["artifact"] = {
                    "path": str(output) + ".om",
                    "sha256": sha256(str(output) + ".om"),
                }
            return code
        if report["group"] == "sensevoice":
            if not compile_model:
                from sensevoice.adapt import prepare

                prepared, _, changes = prepare(
                    report["model"], directory / "adapter", report["frames"], None
                )
                verify_assets(report["source_assets"])
                result.update(
                    status="prepared",
                    preparation=changes,
                    prepared_assets=source_assets(
                        prepared, onnx.load(str(prepared), load_external_data=False)
                    ),
                )
                return 0
            command = [
                sys.executable,
                str(ROOT / "sensevoice/compile.py"),
                "--compile",
                report["model"],
                "--frames",
                str(report["frames"]),
                "--output",
                str(output),
            ]
        else:
            if report.get("direct_atc"):
                source = Path(report["model"])
                prepared_assets = report["source_assets"]
            else:
                source, prepared_assets = materialize(report, directory)
            result.update(
                status="prepared",
                prepared_assets=prepared_assets,
                preparation=report["preparation"],
            )
            if not compile_model:
                return 0
            if report.get("certified_profile"):
                check_installed_cann(report["target"]["cann"])
            for name in ("SOC_VERSION", "ATC_HOST_ENV_OS", "ATC_HOST_ENV_CPU"):
                env.pop(name, None)
            env.update(report["compile_environment"])
            env.setdefault("SOC_VERSION", "Ascend310B1")
            # Keep legacy shell fallback separate from guarded group-level retries.
            env.setdefault("AUTO_FALLBACK", "0")
            command = [
                "bash",
                str(ROOT / "onnx_to_om.sh"),
                str(source),
                str(output),
                report["input_shape"],
            ]
        result.update(status="compiling", command=command)
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        verify_assets(report.get("compiler_assets", []))
        code = subprocess.call(command, env=env)
        artifact = Path(str(output) + ".om")
        result["returncode"] = code
        if code:
            from scripts.retry_convtranspose import retry

            attempt = retry(source, output, report["group"], report["input_shape"], env,
                            Path(str(output) + ".atc.log"))
            if attempt is not None:
                result["fallback_attempt"] = attempt
                if attempt["status"] == "compiled":
                    code = 0
                    result["returncode"] = 0
                    result["numerical_equivalence_checked"] = True
                    result["numerical_equivalence_scope"] = "source_and_rewritten_onnx_cpu"
            if code:
                from scripts.retry_opset import retry as retry_opset

                opset_attempt = retry_opset(source, output, report["group"],
                                            report["input_shape"], env,
                                            Path(str(output) + ".atc.log"))
                if opset_attempt is not None:
                    result["opset_attempt"] = opset_attempt
                    if opset_attempt["status"] == "compiled":
                        code = 0
                        result["returncode"] = 0
                        result["numerical_equivalence_checked"] = True
                        result["numerical_equivalence_scope"] = "source_and_rewritten_onnx_cpu"
            if code:
                artifact.unlink(missing_ok=True)
                result["status"] = "failed"
                return code if code > 0 else 1
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError("Compiler returned zero without a nonempty OM; conversion failed")
        result.update(
            status="compiled",
            compiled=True,
            artifact={"path": str(artifact), "sha256": sha256(artifact)},
        )
        if result["certified_profile"] is not None:
            result["certified_profile"]["status"] = "compiled"
        return 0
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        result_path.write_text(json.dumps(result, indent=2) + "\n")


def adaptive_plan(model, *, enable_shape_retry=True, enable_quant_retry=True, **options):
    """Apply guarded shape and scalar-quantization planning strategies."""
    try:
        return plan(model, **options)
    except ContractViolation as exc:
        if (enable_quant_retry and exc.code == "QUANTIZATION"
                and options.get("group") == "text-encoder" and not options.get("profile_id")):
            from scripts.lower_integer_matmul import lower

            with tempfile.TemporaryDirectory(prefix="onnx-quant-plan-") as temporary:
                candidate = Path(temporary) / "lowered.onnx"
                adaptation = lower(model, candidate)
                report = adaptive_plan(candidate, enable_quant_retry=False, **options)
            original = Path(model).resolve()
            report.update(model=str(original),
                          source_assets=source_assets(original, onnx.load(
                              str(original), load_external_data=False)),
                          selection="quantization-adapter",
                          quantization_adapter={"strategy": "scalar-integer-matmul-lowering",
                                                "lowered": adaptation["lowered"]})
            report.pop("conversion_command", None)
            return report
        if (not enable_shape_retry or options.get("allow_unproven_shapes")
                or options.get("profile_id") or exc.code not in SHAPE_RETRY_CODES
                or options.get("group", "auto") not in {"auto", *SHAPE_ATC_GROUPS}):
            raise
        report = plan(model, **{**options, "allow_unproven_shapes": True})
        report["adaptive_shape_retry"] = {"code": exc.code, "message": str(exc)}
        return report


def main():
    """Print a plan by default; execution requires an explicit compile request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument(
        "--list", action="store_true", help="List export contracts and reference defaults"
    )
    parser.add_argument(
        "--describe-contract",
        choices=list(POLICIES),
        help="Print one export contract without a model",
    )
    parser.add_argument("--group", choices=["auto", "sensevoice", *POLICIES], default="auto")
    parser.add_argument("--profile", help="Select one evidence-backed export profile")
    parser.add_argument(
        "--recognize", action="store_true", help="Describe graph boundary and candidates only"
    )
    for name in ("legacy-root", "reference-runtime", "optimization-python"):
        parser.add_argument("--matcha-" + name, help="Override a local Matcha recipe dependency")
    parser.add_argument("--input-shape")
    roles = parser.add_mutually_exclusive_group()
    roles.add_argument(
        "--feature-input", help="Name of the primary speech feature/state or token input"
    )
    roles.add_argument("--token-input", help="Name of the integer token input for text-encoder")
    parser.add_argument(
        "--primary-output",
        help="Name of the primary logits, Mel, spectrum, waveform or hidden output",
    )
    parser.add_argument("--frames", type=int)
    parser.add_argument("--allow-unproven-shapes", action="store_true",
                        help="Explicitly defer unresolved shapes to ATC; plan/compile also retry this automatically for eligible groups")
    parser.add_argument("--output", type=Path, help="OM output prefix; inspection creates no files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compile", action="store_true", help="Explicitly prepare and compile the selected group"
    )
    mode.add_argument(
        "--prepare", action="store_true", help="Save a prepared ONNX without running ATC"
    )
    mode.add_argument("--plan", action="store_true", help="Read-only planning (the default)")
    args = parser.parse_args()
    if args.describe_contract and (
        args.model is not None or args.list or args.compile or args.prepare or args.plan or args.profile
    ):
        parser.error("--describe-contract is a standalone read-only operation")
    if args.profile and (args.list or args.recognize):
        parser.error("--profile requires a model plan or compile operation")
    if (args.compile or args.prepare) and (args.output is None or args.list):
        parser.error("--compile/--prepare requires --output and a model, without --list")
    if args.prepare and args.allow_unproven_shapes:
        parser.error("--allow-unproven-shapes requires --compile or --plan")
    try:
        if args.describe_contract:
            print(
                json.dumps(describe_contract(args.describe_contract), ensure_ascii=False, indent=2)
            )
            return 0
        if args.list:
            from dataclasses import asdict

            print(
                json.dumps(
                    {
                        "groups": {
                            "sensevoice": {"runtime_boundary": "Existing SenseVoice adapter"},
                            **{
                                k: {**asdict(v), "contract": describe_contract(k)}
                                for k, v in POLICIES.items()
                            },
                        },
                        "reference_profiles": json.loads(PROFILES.read_text())["profiles"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.model is None:
            parser.error("model is required unless --list is used")
        if args.recognize:
            if args.compile or args.prepare:
                parser.error("--recognize cannot prepare or compile")
            print(
                json.dumps(
                    recognize(onnx.load(str(args.model), load_external_data=False)), indent=2
                )
            )
            return 0
        report = adaptive_plan(
            args.model,
            enable_shape_retry=not args.prepare,
            group=args.group,
            shape=args.input_shape,
            frames=args.frames,
            output=args.output,
            feature_input=args.feature_input,
            primary_output=args.primary_output,
            token_input=args.token_input,
            matcha_recipe={
                key: value
                for key in ("legacy_root", "reference_runtime", "optimization_python")
                if (value := getattr(args, "matcha_" + key)) is not None
            },
            allow_unproven_shapes=args.allow_unproven_shapes,
            profile_id=args.profile,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.compile or args.prepare:
            return execute(report, args.output, compile_model=args.compile)
        return 0
    except ContractViolation as exc:
        print(
            json.dumps(
                {"status": "contract_rejected", "code": exc.code, "message": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        IndexError,
        DecodeError,
        onnx.checker.ValidationError,
        onnx.shape_inference.InferenceError,
    ) as exc:
        print(f"Model group check failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
