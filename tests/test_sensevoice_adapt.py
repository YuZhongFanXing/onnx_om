import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sensevoice'))
from adapt import adapt, input_shape, prepare


def model(nodes, inputs, outputs, weights=()):
    return h.make_model(h.make_graph(nodes, 'test', inputs, outputs, list(weights)),
                        opset_imports=[h.make_opsetid('', 13)], ir_version=8)


def run(m, data):
    onnx.checker.check_model(m)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    return ort.InferenceSession(m.SerializeToString(), opts, providers=['CPUExecutionProvider']).run(None, data)


class AdaptTest(unittest.TestCase):
    def quant_model(self):
        weights = [nh.from_array(np.array([[1, 2], [3, 4]], np.int8), 'w'),
                   nh.from_array(np.array(1, np.int8), 'z'),
                   nh.from_array(np.array([0.5, 0.25], np.float32), 's')]
        return model([
            h.make_node('DynamicQuantizeLinear', ['x'], ['q', 'a_s', 'a_z']),
            h.make_node('MatMulInteger', ['q', 'w', 'a_z', 'z'], ['mm']),
            h.make_node('Cast', ['mm'], ['cast'], to=T.FLOAT),
            h.make_node('Mul', ['s', 'a_s'], ['scales']),
            h.make_node('Mul', ['scales', 'cast'], ['out']),
        ], [h.make_tensor_value_info('x', T.FLOAT, [1, 2])],
            [h.make_tensor_value_info('out', T.FLOAT, [1, 2])], weights)

    def test_one_unnamed_matmul_per_channel_weights(self):
        m = self.quant_model()
        changes = adapt(m, 'x', expect_matmuls=1)
        data = np.array([[2, 5]], np.float32)
        np.testing.assert_allclose(run(m, {'x': data})[0], data @ np.array([[0, .25], [1, .75]], np.float32))
        self.assertEqual(changes['converted_matmuls'], 1)
        self.assertFalse(any(n.op_type == 'DynamicQuantizeLinear' for n in m.graph.node))

    def test_mismatched_zero_point_is_rejected(self):
        m = self.quant_model(); m.graph.node[1].input[2] = 'z'
        with self.assertRaisesRegex(ValueError, 'matching zero point'):
            adapt(m, 'x')

    def test_unused_domain_is_removed_but_live_custom_operator_is_rejected(self):
        m = self.quant_model()
        m.opset_import.append(h.make_opsetid('unused.exporter', 1))
        changes = adapt(m, 'x')
        self.assertEqual(changes['removed_unused_opset_domains'], ['unused.exporter'])
        m = self.quant_model(); m.graph.node[0].domain = 'custom'
        with self.assertRaisesRegex(ValueError, 'Custom domains'):
            adapt(m, 'x')

    def test_mask_matches_connections_and_offset_not_names(self):
        m = model([
            h.make_node('Add', ['x_length', 'six'], ['len']),
            h.make_node('ReduceMax', ['len'], ['max'], keepdims=0, name='renamed_mask'),
            h.make_node('Cast', ['max'], ['limit'], to=T.INT64),
            h.make_node('Range', ['zero', 'limit', 'one'], ['out']),
        ], [h.make_tensor_value_info('x', T.FLOAT, [1, 16, 560]),
            h.make_tensor_value_info('x_length', T.INT32, [1])],
            [h.make_tensor_value_info('out', T.INT64, [None])],
            [nh.from_array(np.array(6, np.int32), 'six'), nh.from_array(np.array(0, np.int64), 'zero'),
             nh.from_array(np.array(1, np.int64), 'one')])
        changes = adapt(m, 'x')
        result = run(m, {'x': np.zeros((1,16,560), np.float32), 'x_length': np.array([7], np.int32)})
        np.testing.assert_array_equal(result[0], np.arange(22))
        self.assertEqual(changes['mask_repairs'][0]['prompt_frames'], 6)

    def test_two_input_ascend_signature(self):
        m = model([], [h.make_tensor_value_info('x', T.FLOAT, [1, 'T', 560]),
                       h.make_tensor_value_info('prompt', T.INT32, [4])], [])
        self.assertEqual(input_shape(m, 512)[0], 'x:1,512,560;prompt:4')

    def test_prepare_inlines_local_function_before_custom_op_check(self):
        function = h.make_function(
            'example', 'IdentityFunction', ['a'], ['b'],
            [h.make_node('Identity', ['a'], ['b'])],
            opset_imports=[h.make_opsetid('', 13)],
        )
        m = h.make_model(h.make_graph(
            [h.make_node('IdentityFunction', ['x'], ['y'], domain='example')],
            'sensevoice-function',
            [h.make_tensor_value_info('x', T.FLOAT, [1, 16, 560]),
             h.make_tensor_value_info('x_length', T.INT32, [1]),
             h.make_tensor_value_info('language', T.INT32, [1]),
             h.make_tensor_value_info('text_norm', T.INT32, [1])],
            [h.make_tensor_value_info('y', T.FLOAT, [1, 16, 560])],
        ), opset_imports=[h.make_opsetid('', 13), h.make_opsetid('example', 1)],
            functions=[function], ir_version=8)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.onnx'
            onnx.save(m, source)
            candidate, shape, changes = prepare(source, Path(directory) / 'prepared', 16)
            self.assertEqual(changes['inlined_functions'], 1)
            self.assertEqual(shape, 'x:1,16,560;x_length:1;language:1;text_norm:1')
            self.assertFalse(onnx.load(str(candidate)).functions)
            self.assertEqual([n.op_type for n in onnx.load(str(candidate)).graph.node], ['Identity'])


if __name__ == '__main__':
    unittest.main()
