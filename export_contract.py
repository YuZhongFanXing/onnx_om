"""Declare the shared export boundary for deterministic graph components."""

import onnx

CONTRACT_ID = "speech-components/1"
TEXT_CONTRACT_ID = "text-components/1"
BATCH_SIZE = 1
FLOAT_TYPES = frozenset({onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16})
INTEGER_TYPES = frozenset({onnx.TensorProto.INT32, onnx.TensorProto.INT64})
TENSOR_TYPES = FLOAT_TYPES | INTEGER_TYPES | {onnx.TensorProto.BOOL}
INTERNAL_TENSOR_TYPES = TENSOR_TYPES | {onnx.TensorProto.UINT8}
STANDARD_DOMAINS = ("", "ai.onnx")
MAX_SHAPE_ELEMENTS = 4096
SHAPE_OPERATIONS = frozenset(
    {
        "Gather",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Concat",
        "Unsqueeze",
        "Squeeze",
        "Cast",
        "Slice",
        "Reshape",
        "Identity",
        "Range",
        "Where",
        "Equal",
        "Greater",
        "Less",
        "Min",
        "Max",
        "Mod",
        "Neg",
        "Abs",
    }
)


class ContractViolation(ValueError):
    """Identify a failed export precondition independently of compiler errors."""

    def __init__(self, code, message):
        """Describe the failed export precondition.

        Args:
            code: Stable machine-readable precondition identifier.
            message: Explanation of the rejected graph or interface.
        """
        super().__init__(message)
        self.code = code


def graph_definition(contract_id=CONTRACT_ID):
    """Describe the shared, model-independent normalization boundary."""
    return {
        "id": contract_id,
        "batch_size": BATCH_SIZE,
        "tensor_types": sorted(onnx.TensorProto.DataType.Name(value) for value in TENSOR_TYPES),
        "internal_tensor_types": sorted(
            onnx.TensorProto.DataType.Name(value) for value in INTERNAL_TENSOR_TYPES
        ),
        "operator_domains": list(STANDARD_DOMAINS),
        "onnx_compatibility": "Model must pass the selected ONNX installation's schema and IR checks",
        "local_functions": "Inline standard bodies before graph validation",
        "dead_nodes": "Remove nodes unreachable from graph outputs; preserve the input interface",
        "control_flow": "Excluded",
        "random_sampling": "External inputs only; Dropout must have a proven inference mode",
        "quantization": "Excluded from generic components; SenseVoice has a separate adapter",
        "input_shapes": "Complete positive fixed dimensions; scalar inputs remain scalar",
        "initializers": "Frozen weights/constants; initializer-backed inputs must not be overridden",
        "intermediate_shapes": "Every live tensor must have an inferred fixed shape and supported type",
        "output_shapes": "Reinfer from inputs and operations; positive fixed dimensions required",
        "shape_folding": {
            "sources": "Immutable integer constants and inferred tensor dimensions only",
            "operators": sorted(SHAPE_OPERATIONS | {"Constant", "Shape", "Size"}),
            "max_expression_elements": MAX_SHAPE_ELEMENTS,
            "external_constants": "Load bounded integer/bool shape constants before inference",
            "iteration": "Infer and fold until no additional expression can be folded",
        },
        "source_assets": "Fingerprint all source assets and recheck before and after preparation",
        "compiler_support": "Outside this export contract; ATC and device validation are separate",
    }
