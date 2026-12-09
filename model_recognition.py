"""Recognize graph boundaries without claiming compiler compatibility."""

import json
from pathlib import Path

import onnx


def recognize(model):
    """Return evidence, candidates and a conservative automatic dispatch target."""
    metadata = {p.key: p.value for p in model.metadata_props}
    weights = {v.name for v in model.graph.initializer}
    inputs = [v for v in model.graph.input if v.name not in weights]
    names = {v.name for v in inputs}
    outputs = {v.name for v in model.graph.output}
    kind = metadata.get("model_type", "").lower()
    result = dict(
        graph_kind="unknown",
        candidates=[],
        auto_group=None,
        evidence=[],
        compiled=False,
        architecture_verified=False,
    )
    if kind == "sense_voice_ctc" and names in (
        {"x", "x_length", "language", "text_norm"},
        {"speech", "speech_lengths", "language", "textnorm"},
        {"x", "prompt"},
    ):
        result.update(
            graph_kind="component",
            candidates=["sensevoice"],
            evidence=["SenseVoice metadata and known input interface"],
        )
    elif (
        kind == "matcha-tts"
        and names == {"x", "x_length", "noise_scale", "length_scale"}
        and outputs == {"mel"}
    ):
        result.update(
            graph_kind="complete-model",
            candidates=["matcha-full"],
            evidence=["Matcha metadata and complete text-to-Mel interface"],
            required_preparation="Known Matcha family recipe; not a single-step estimator",
        )
    elif kind == "matcha-tts vocos" and names == {"mels"} and outputs == {"mag", "x", "y"}:
        result.update(
            graph_kind="component",
            candidates=["vocos"],
            auto_group="vocos",
            evidence=["Vocos metadata and spectral interface"],
        )
    elif kind.endswith("ctc") and kind != "sense_voice_ctc":
        features = [
            v
            for v in inputs
            if v.type.tensor_type.elem_type in (1, 10) and len(v.type.tensor_type.shape.dim) == 3
        ]
        if len(features) == 1:
            result.update(
                graph_kind="component",
                candidates=["ctc"],
                auto_group="ctc",
                evidence=["CTC metadata and one rank-3 floating feature input"],
            )
    if result["graph_kind"] == "unknown":
        from scripts.pcm_output import analyze as analyze_pcm_output

        pcm = analyze_pcm_output(model)
        pcm_features = [v for v in inputs if v.type.HasField("tensor_type")
                        and v.type.tensor_type.elem_type in (onnx.TensorProto.FLOAT,
                                                             onnx.TensorProto.FLOAT16)
                        and len(v.type.tensor_type.shape.dim) == 3]
        if pcm is not None and len(pcm_features) == 1:
            result.update(graph_kind="component", candidates=["hifigan"],
                          auto_group="hifigan", feature_input=pcm_features[0].name,
                          output_adapter=pcm,
                          evidence=["Named INT16 waveform output has a terminal floating PCM conversion"])
    if result["graph_kind"] == "unknown":
        integer_tokens = [
            v
            for v in inputs
            if v.type.tensor_type.elem_type in (6, 7) and len(v.type.tensor_type.shape.dim) == 2
        ]
        if integer_tokens:
            result.update(
                candidates=["text-encoder", "parallel-acoustic"],
                evidence=["Integer token interface is ambiguous without model semantics"],
            )
        elif {"state", "mu", "time_embedding"} <= names:
            result.update(
                candidates=["flow-estimator"],
                evidence=["Estimator-like interface; declare the computation boundary"],
            )
        else:
            features = [
                v for v in inputs
                if v.type.HasField("tensor_type")
                and v.type.tensor_type.elem_type in (onnx.TensorProto.FLOAT,
                                                     onnx.TensorProto.FLOAT16)
                and len(v.type.tensor_type.shape.dim) == 3
            ]
            waves = [
                v for v in model.graph.output
                if v.type.HasField("tensor_type")
                and v.type.tensor_type.elem_type in (onnx.TensorProto.FLOAT,
                                                     onnx.TensorProto.FLOAT16)
                and (len(v.type.tensor_type.shape.dim) == 2 or (
                    len(v.type.tensor_type.shape.dim) == 3
                    and v.type.tensor_type.shape.dim[1].HasField("dim_value")
                    and v.type.tensor_type.shape.dim[1].dim_value == 1))
            ]
            primary_features = [
                v for v in features
                if not (v.type.tensor_type.shape.dim[1].HasField("dim_value")
                        and v.type.tensor_type.shape.dim[1].dim_value == 1)
            ]
            feature = (features[0] if len(features) == 1 else
                       primary_features[0] if len(primary_features) == 1 else None)
            feature_names = {v.name for v in features}
            other_inputs = [v for v in inputs if v.name not in feature_names]
            auxiliary_features = [v for v in features if v is not feature]
            if (feature is not None and len(waves) == 1 and len(model.graph.output) == 1
                    and all(v.type.tensor_type.shape.dim[1].HasField("dim_value")
                            and v.type.tensor_type.shape.dim[1].dim_value == 1
                            for v in auxiliary_features)
                    and all(v.type.HasField("tensor_type")
                            and len(v.type.tensor_type.shape.dim) <= 1
                            for v in other_inputs)):
                result.update(
                    candidates=["hifigan"],
                    evidence=["Rank-3 floating feature input and mono floating output; "
                              "confirm waveform semantics before declaring the group"],
                )
                if waves[0].name.lower() in {
                    "wave", "wav", "audio", "waveform", "output_audio"
                }:
                    result.update(
                        graph_kind="component", auto_group="hifigan",
                        feature_input=feature.name,
                        evidence=["Floating feature input and explicitly named waveform output"],
                    )
    return result


def matcha_options(root, overrides=None):
    """Resolve local legacy recipe dependencies separately from graph recognition."""
    options = dict(
        legacy_root=str(root.parent / "orangepi_pinyin_test"),
        reference_runtime="/root/models/matcha-acoustic-split-ascend310b1",
        optimization_python=str(root.parents[1] / ".venv/bin/python"),
    )
    options.update(overrides or {})
    return {key: str(Path(value).absolute()) for key, value in options.items()}


def matcha_history(options):
    """Read the authoritative source fingerprint for the available legacy recipe."""
    path = Path(options["legacy_root"]) / "results/matcha_bilingual_npu/export.log"
    text = path.read_text()
    return json.loads(text[text.index("{") :])["original_sha256"]
