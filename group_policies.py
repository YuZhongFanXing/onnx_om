"""Interface contracts for explicitly selected speech and text graph components."""

import hashlib
import json
from dataclasses import asdict, dataclass

import onnx
from export_contract import (
    BATCH_SIZE,
    FLOAT_TYPES,
    INTERNAL_TENSOR_TYPES,
    INTEGER_TYPES,
    TENSOR_TYPES,
    TEXT_CONTRACT_ID,
    ContractViolation,
    graph_definition,
)


@dataclass(frozen=True)
class GroupPolicy:
    """Describe the interface and runtime boundary of a declared component.

    Parameters:
        input_kind: Whether the primary input holds features or token IDs.
        feature_ranks: Accepted ranks for floating-point primary inputs.
        output_ranks: Accepted ranks of the primary floating-point output.
        runtime_boundary: Work excluded from this compiled component.
        output_relation: Relationship to check after shape inference.
    """

    input_kind: str
    output_ranks: tuple[int, ...]
    runtime_boundary: str
    feature_ranks: tuple[int, ...] = (3,)
    output_relation: str = "batch"


POLICIES = {
    "ctc": GroupPolicy("features", (3,), "Feature extraction and CTC decoding remain outside OM"),
    "ctc-waveform": GroupPolicy(
        "features", (3,),
        "Raw waveform and neural feature extraction are inside OM; CTC decoding remains outside",
        (2,),
    ),
    "parallel-acoustic": GroupPolicy(
        "tokens-or-features",
        (3,),
        "FastSpeech/FastPitch-style prepared parallel graph; length expansion may need a separate CPU stage",
    ),
    "flow-estimator": GroupPolicy(
        "features",
        (3,),
        "One estimator step; noise generation and iterative scheduling remain outside OM",
        output_relation="same-as-input",
    ),
    "matcha-estimator": GroupPolicy(
        "features",
        (3,),
        "Prepared Matcha estimator only; prefix and Euler scheduling remain outside OM",
        output_relation="same-as-input",
    ),
    "hifigan": GroupPolicy(
        "features",
        (2, 3),
        "Parallel waveform generator; text frontend and acoustic model remain outside OM",
        (3, 4),
        output_relation="mono-waveform",
    ),
    "vocos": GroupPolicy(
        "features",
        (3,),
        "Spectral vocoder network only; inverse STFT and chunk assembly remain outside OM",
        output_relation="three-equal-spectra",
    ),
    "text-encoder": GroupPolicy(
        "tokens",
        (3,),
        "Fixed-length backbone only; tokenization, verdict positions, readout and calibration remain outside OM",
        output_relation="token-sequence",
    ),
}


def describe_contract(group):
    """Expose the authoritative graph and component rules with a definition digest."""
    definition = {"graph": graph_definition(), "component": asdict(POLICIES[group])}
    if POLICIES[group].input_kind == "tokens":
        definition["graph"] = graph_definition(TEXT_CONTRACT_ID)
    encoded = json.dumps(definition, sort_keys=True).encode()
    return {
        "group": group,
        "definition": definition,
        "definition_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def select_tensor(values, requested, types, ranks, role):
    """Resolve a tensor role from an explicit name or one unambiguous interface."""
    candidates = [
        v
        for v in values
        if v.type.HasField("tensor_type")
        and v.type.tensor_type.elem_type in types
        and len(v.type.tensor_type.shape.dim) in ranks
    ]
    if requested is None and len(candidates) > 1 and role in {"token input", "--token-input"}:
        conventional = [value for value in candidates if value.name == "input_ids"]
        if len(conventional) == 1:
            candidates = conventional
    if requested is not None:
        candidates = [v for v in candidates if v.name == requested]
    if len(candidates) != 1:
        raise ContractViolation(
            "INTERFACE_ROLE",
            f"Select one {role} matching the group type/rank contract; "
            f"candidates: {[v.name for v in candidates]}",
        )
    return candidates[0]


def validate_tensor_types(model, inputs):
    """Check explicit precision without using exporter intermediate annotations."""
    for value in [*inputs, *model.graph.output]:
        if not value.type.HasField("tensor_type"):
            raise ContractViolation("TENSOR_TYPE", "Only tensor interfaces are accepted")
        if value.type.tensor_type.elem_type not in TENSOR_TYPES:
            raise ContractViolation(
                "TENSOR_TYPE",
                f"Unsupported tensor precision for {value.name}; use a floating export",
            )
    for value in model.graph.initializer:
        if value.data_type not in FLOAT_TYPES | INTEGER_TYPES | {onnx.TensorProto.BOOL}:
            raise ContractViolation(
                "TENSOR_TYPE",
                "Quantized or unsupported-precision weights require a dedicated adapter",
            )
    accepted_types = INTERNAL_TENSOR_TYPES
    for node in model.graph.node:
        for attribute in node.attribute:
            if (
                node.op_type == "Cast"
                and attribute.name == "to"
                and attribute.i not in INTERNAL_TENSOR_TYPES
            ):
                raise ContractViolation(
                    "TENSOR_TYPE", "Unsupported Cast precision; use FP32/FP16 computation"
                )
            if (
                attribute.type == onnx.AttributeProto.TENSOR
                and attribute.t.data_type not in accepted_types
            ):
                raise ContractViolation("TENSOR_TYPE", "Unsupported constant tensor precision")


def input_role(group, feature_input=None, token_input=None):
    """Resolve primary-input options consistently for planning and validation."""
    policy = POLICIES.get(group)
    tokens = policy is not None and policy.input_kind == "tokens"
    if token_input is not None and (not tokens or feature_input is not None):
        raise ContractViolation(
            "INTERFACE_ROLE", "--token-input requires --group text-encoder without --feature-input"
        )
    if tokens and feature_input is not None:
        raise ContractViolation("INTERFACE_ROLE", "Use --token-input for text-encoder")
    return ("token_input", token_input) if tokens else ("feature_input", feature_input)


def validate_component(
    model, inputs, group, feature_input=None, primary_output=None, token_input=None
):
    """Check the inferred interface of a declared graph component."""
    policy = POLICIES[group]
    validate_tensor_types(model, inputs)
    role, requested = input_role(group, feature_input, token_input)
    candidates = []
    for value in inputs:
        tensor = value.type.tensor_type
        if (
            policy.input_kind != "tokens"
            and tensor.elem_type in FLOAT_TYPES
            and len(tensor.shape.dim) in policy.feature_ranks
        ):
            candidates.append(value)
        elif (
            policy.input_kind in ("tokens-or-features", "tokens")
            and tensor.elem_type in INTEGER_TYPES
            and len(tensor.shape.dim) == 2
        ):
            candidates.append(value)
    feature = select_tensor(
        candidates,
        requested,
        FLOAT_TYPES | INTEGER_TYPES,
        (2, 3, 4),
        "--" + role.replace("_", "-"),
    )
    if group == "vocos" and primary_output is None and len(model.graph.output) == 3:
        primary_output = model.graph.output[0].name
    output = select_tensor(
        model.graph.output, primary_output, FLOAT_TYPES, policy.output_ranks, "--primary-output"
    )
    if group == "vocos":
        if len(model.graph.output) != 3 or any(
            v.type.tensor_type.elem_type not in FLOAT_TYPES
            or len(v.type.tensor_type.shape.dim) != 3
            for v in model.graph.output
        ):
            raise ContractViolation(
                "INTERFACE_OUTPUTS", "Vocos spectral export requires three rank-3 floating outputs"
            )
    return {
        role: feature.name,
        "primary_output": output.name,
        "runtime_boundary": policy.runtime_boundary,
    }


def validate_prepared_interface(model, group, roles):
    """Check inferred component relationships independently of model identity."""
    inputs = {value.name: value for value in model.graph.input}
    outputs = {value.name: value for value in model.graph.output}
    role, _ = input_role(group)
    feature = inputs[roles[role]].type.tensor_type
    primary = outputs[roles["primary_output"]].type.tensor_type
    input_shape = [dimension.dim_value for dimension in feature.shape.dim]
    output_shape = [dimension.dim_value for dimension in primary.shape.dim]
    if input_shape[0] != BATCH_SIZE or output_shape[0] != BATCH_SIZE:
        raise ContractViolation("BATCH_SIZE", "Selected component input and output require batch 1")
    relation = POLICIES[group].output_relation
    if relation == "token-sequence" and output_shape[:2] != input_shape:
        raise ContractViolation(
            "OUTPUT_RELATION",
            "Hidden states must have shape [1,tokens,hidden] matching token input",
        )
    if relation == "same-as-input" and output_shape != input_shape:
        raise ContractViolation(
            "OUTPUT_RELATION", "Estimator output shape must equal the selected state input shape"
        )
    if relation == "mono-waveform" and len(output_shape) == 3 and output_shape[1] != 1:
        raise ContractViolation(
            "OUTPUT_RELATION", "Waveform output must use [1,samples] or [1,1,samples]"
        )
    if relation == "three-equal-spectra" and any(
        [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] != output_shape
        for value in model.graph.output
    ):
        raise ContractViolation(
            "OUTPUT_RELATION", "All three spectral outputs must have identical shapes"
        )
