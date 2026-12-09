"""Guard graph-derived parallel TTS partitions against overlap and layout drift."""

import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper as h

from scripts.auto_parallel_boundaries import propose
from scripts.find_parallel_parity_inputs import find
from scripts.full_graph import audit


def fixture(transformer=False):
    scalar = lambda name, value: h.make_node("Constant", [], [name],
        value=h.make_tensor(name + "_value", TensorProto.INT64, [1], [value]))
    shape = h.make_node("Constant", [], ["mask_shape"],
        value=h.make_tensor("mask_shape_value", TensorProto.INT64,
                            [2] if transformer else [3],
                            [1, 4] if transformer else [1, 1, 4]))
    ones = h.make_node("ConstantOfShape", ["mask_shape"], ["mask_ones"],
        value=h.make_tensor("one", TensorProto.FLOAT, [1], [1.0]))
    zeros = h.make_node("ConstantOfShape", ["mask_shape"], ["mask_zeros"])
    nodes = [
        h.make_node("Gather", ["embedding", "x"], ["embedded"]),
        scalar("scale_index", 0),
        h.make_node("Gather", ["scales", "scale_index"], ["duration_scale"]),
        h.make_node("Mul", ["embedded", "duration_scale"], ["hidden"]),
        h.make_node("Shape", ["x"], ["x_shape"]),
        h.make_node("Expand", ["x_lengths", "x_shape"], ["durations"]),
        h.make_node("ReduceSum", ["durations"], ["duration_total"], keepdims=0),
        h.make_node("Shape", ["hidden"], ["hidden_shape"]),
        h.make_node("ConstantOfShape", ["hidden_shape"], ["alignment"],
                    value=h.make_tensor("alignment_one", TensorProto.FLOAT, [1], [1.0])),
        h.make_node("MatMul", ["alignment", "hidden"], ["expanded"],
                    name="/feature_upsampler/MatMul"),
        shape, ones, zeros,
        h.make_node("Sub", ["mask_ones", "mask_zeros"], ["mask"], name="/decoder/Sub"),
    ]
    if transformer:
        nodes.extend([
            h.make_node("Constant", [], ["not_source"], value=h.make_tensor(
                "not_source_value", TensorProto.BOOL, [1, 4], [False] * 4)),
            h.make_node("Not", ["not_source"], ["not_mask"], name="/Not_1"),
            h.make_node("Transpose", ["expanded"], ["decoder_transposed"],
                        perm=[1, 0, 2]),
            h.make_node("Mul", ["decoder_transposed", "mask"], ["decoder_masked"]),
            h.make_node("Cast", ["not_mask"], ["not_float"], to=TensorProto.FLOAT),
            h.make_node("Mul", ["decoder_masked", "not_float"], ["decoder_masked_2"]),
            h.make_node("Transpose", ["decoder_masked_2"], ["mel"], perm=[1, 2, 0]),
        ])
    else:
        nodes.extend([
            h.make_node("Transpose", ["expanded"], ["decoder_transposed"],
                        perm=[0, 2, 1]),
            h.make_node("Mul", ["decoder_transposed", "mask"], ["decoder_masked"]),
            h.make_node("Transpose", ["decoder_masked"], ["mel"], perm=[0, 2, 1]),
        ])
    nodes.extend([
        h.make_node("Conv", ["mel", "wave_weight"], ["wave_pre"],
                    name="/wav_generator/embed/Conv"),
    ])
    if transformer:
        nodes.append(h.make_node("Cast", ["not_mask"], ["vocoder_mask"],
                                 to=TensorProto.FLOAT))
    nodes.extend([
        h.make_node("Mul", ["wave_pre", "vocoder_mask" if transformer else "mask"],
                    ["wave_masked"]),
        scalar("squeeze_axis", 1),
        h.make_node("Squeeze", ["wave_masked", "squeeze_axis"], ["wav"]),
        h.make_node("Shape", ["wav"], ["wave_shape"]),
        scalar("wave_axis", 1),
        h.make_node("Gather", ["wave_shape", "wave_axis"], ["wave_count"]),
        scalar("unsqueeze_axis", 0),
        h.make_node("Unsqueeze", ["wave_count", "unsqueeze_axis"], ["wav_lengths"]),
    ])
    model = h.make_model(h.make_graph(nodes, "parallel fixture", [
        h.make_tensor_value_info("x", TensorProto.INT64, [1, 4]),
        h.make_tensor_value_info("x_lengths", TensorProto.INT64, [1]),
        h.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
    ], [
        h.make_tensor_value_info("wav", TensorProto.FLOAT, [1, 4]),
        h.make_tensor_value_info("wav_lengths", TensorProto.INT64, [1]),
        h.make_tensor_value_info("durations", TensorProto.INT64, [1, 4]),
    ], initializer=[
        h.make_tensor("embedding", TensorProto.FLOAT, [8, 4], [0.1] * 32),
        h.make_tensor("wave_weight", TensorProto.FLOAT, [1, 4, 1], [0.2] * 4),
    ]), opset_imports=[h.make_opsetid("", 17)])
    return model


class AutoParallelBoundariesTest(unittest.TestCase):
    def test_symbolic_scale_dimension_is_fixed_by_profile(self):
        model = fixture()
        scale = next(value for value in model.graph.input if value.name == "scales")
        scale.type.tensor_type.shape.dim[0].ClearField("dim_value")
        scale.type.tensor_type.shape.dim[0].dim_param = "control_count"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "symbolic-scales.onnx"
            onnx.save(model, source)
            candidate = propose(source, tokens=4, frames=4)
            self.assertIn("scales:3", candidate["components"][0]["input_shape"])

    def test_wave_embedding_weight_can_be_a_constant_node(self):
        model = fixture()
        weights = model.graph.initializer
        index = next(index for index, value in enumerate(weights)
                     if value.name == "wave_weight")
        weight = weights[index]
        constant = h.make_node("Constant", [], ["wave_weight"], value=weight)
        conv_index = next(index for index, node in enumerate(model.graph.node)
                          if node.op_type == "Conv")
        model.graph.node.insert(conv_index, constant)
        del weights[index]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "constant-weight.onnx"
            onnx.save(model, source)
            candidate = propose(source, tokens=4, frames=4)
            coverage = audit(source, candidate)
            self.assertEqual(coverage["nodes"],
                             coverage["covered_neural_nodes"] + coverage["host_nodes"])

    def test_interface_roles_survive_renaming(self):
        model = fixture()
        names = {"x": "token_values", "x_lengths": "token_count",
                 "scales": "synthesis_controls", "wav": "audio_samples",
                 "wav_lengths": "audio_count", "durations": "token_durations"}
        for value in (*model.graph.input, *model.graph.output):
            value.name = names.get(value.name, value.name)
        for node in model.graph.node:
            for values in (node.input, node.output):
                for index, name in enumerate(values):
                    values[index] = names.get(name, name)
            node.name = ""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "renamed.onnx"
            onnx.save(model, source)
            candidate = propose(source, tokens=4, frames=4)
            roles = candidate["interface_roles"]
            self.assertEqual(roles["tokens"], "token_values")
            self.assertEqual(roles["wave"], "audio_samples")
            self.assertEqual(candidate["components"][0]["token_input"], "token_values")
            self.assertEqual(candidate["components"][2]["outputs"], ["audio_samples"])
            inputs = find(source, "token_durations", 4, 16, Path(directory),
                          roles["tokens"], roles["lengths"], roles["scales"])
            self.assertEqual(len(inputs), 2)
            self.assertTrue(all(item["frames"] == 16 for item in inputs))

    def test_boundaries_do_not_depend_on_exporter_names(self):
        for transformer in (False, True):
            with self.subTest(transformer=transformer), tempfile.TemporaryDirectory() as directory:
                model = fixture(transformer=transformer)
                names = {name: f"tensor_{index}" for index, name in enumerate(dict.fromkeys(
                    name for node in model.graph.node
                    for name in (*node.input, *node.output) if name))}
                for value in (*model.graph.input, *model.graph.output,
                              *model.graph.value_info, *model.graph.initializer):
                    value.name = names.get(value.name, value.name)
                for node in model.graph.node:
                    node.name = ""
                    for values in (node.input, node.output):
                        for index, name in enumerate(values):
                            values[index] = names.get(name, name)
                source = Path(directory) / "unnamed.onnx"
                onnx.save(model, source)
                candidate = propose(source, tokens=4, frames=4)
                coverage = audit(source, candidate)
                self.assertEqual(coverage["nodes"],
                                 coverage["covered_neural_nodes"] + coverage["host_nodes"])

    def test_generated_boundaries_cover_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "parallel.onnx"
            onnx.save(fixture(), source)
            candidate = propose(source, tokens=4, frames=4)
            coverage = audit(source, candidate)
            self.assertEqual(coverage["nodes"],
                             coverage["covered_neural_nodes"] + coverage["host_nodes"])
            self.assertEqual([item["group"] for item in candidate["components"]],
                             ["text-encoder", "parallel-acoustic", "hifigan"])

    def test_transformer_mask_boundaries_cover_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "parallel.onnx"
            onnx.save(fixture(transformer=True), source)
            candidate = propose(source, tokens=4, frames=4)
            coverage = audit(source, candidate)
            self.assertEqual(coverage["nodes"],
                             coverage["covered_neural_nodes"] + coverage["host_nodes"])
            self.assertIn("not_mask:bool:1,4", candidate["components"][1]["boundary_shapes"])
            self.assertIn("not_mask", candidate["components"][2]["inputs"])

    def test_different_decoder_layout_is_rejected(self):
        model = fixture()
        transpose = next(node for node in model.graph.node if "mel" in node.output)
        transpose.attribute[0].ints[:] = [2, 0, 1]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "parallel.onnx"
            onnx.save(model, source)
            with self.assertRaisesRegex(ValueError, "layout differs"):
                propose(source, tokens=4, frames=4)


if __name__ == "__main__":
    unittest.main()
