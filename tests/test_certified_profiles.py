"""Certified profiles constrain exports without treating a class name as proof."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_contract import ContractViolation
from certified_profiles import check_installed_cann
from graph_preparation import sha256
from group_policies import describe_contract
from model_groups import execute, graph_signature, plan


def ctc_model(weight=1.0):
    graph = helper.make_graph(
        [helper.make_node("Mul", ["features", "weight"], ["logits"])],
        "certified ctc fixture",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 16, 80])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 16, 80])],
        [numpy_helper.from_array(np.array(weight, dtype=np.float32), "weight")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def variable_text_encoder():
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["embedding", "tokens"], ["encoded"]),
            helper.make_node("Compress", ["encoded", "mask"], ["hidden"], axis=1),
        ],
        "variable text encoder",
        [helper.make_tensor_value_info("tokens", TensorProto.INT64, [1, 8]),
         helper.make_tensor_value_info("mask", TensorProto.BOOL, [8])],
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, "tokens", 4])],
        [numpy_helper.from_array(np.ones((16, 4), dtype=np.float32), "embedding")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class CertifiedProfilesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "ctc.onnx"
        self.model = ctc_model()
        onnx.save(self.model, self.source)
        self.profile = {
            "id": "ctc-fixture-v1",
            "group": "ctc",
            "exporter": "test-exporter",
            "exporter_revision": "fixture-v1",
            "contract_sha256": describe_contract("ctc")["definition_sha256"],
            "graph_signature": graph_signature(self.model),
            "input_shape": "features:1,16,80",
            "feature_input": "features",
            "primary_output": "logits",
            "target": {"soc": "Ascend310B1", "cann": "8.0.0", "host_os": "linux",
                       "host_cpu": "aarch64"},
            "compile_environment": {
                "ATC_INPUT_FORMAT": "ND",
                "ATC_PRECISION_MODE": "allow_fp32_to_fp16",
                "SOC_VERSION": "Ascend310B1",
                "ATC_HOST_ENV_OS": "linux",
                "ATC_HOST_ENV_CPU": "aarch64",
            },
            "evidence": [{
                "source_assets": [{"path": str(self.source), "sha256": sha256(self.source)}],
                "om_sha256": "a" * 64,
                "atc_report_sha256": "b" * 64,
                "atc_returncode": 0,
            }],
        }

    def certify(self, **kwargs):
        return plan(self.source, profile_id=self.profile["id"],
                    certified_profiles=[self.profile], **kwargs)

    def test_profile_matches_same_graph_with_changed_float_weights(self):
        first = self.certify()
        self.assertEqual(first["group"], "ctc")
        self.assertEqual(first["input_shape"], "features:1,16,80")
        self.assertEqual(first["status"], "requires_atc_validation")
        self.assertEqual(first["certified_profile"]["id"], "ctc-fixture-v1")
        self.assertEqual(first["certified_profile"]["status"], "requires_atc_validation")
        self.assertIn("--profile ctc-fixture-v1", first["conversion_command"])

        onnx.save(ctc_model(weight=2.0), self.source)
        second = self.certify()
        self.assertEqual(second["group"], "ctc")
        self.assertEqual(second["status"], "requires_atc_validation")

    def test_mismatched_structure_shape_and_group_are_not_certified(self):
        wrong_shape = copy.deepcopy(self.profile)
        wrong_shape["input_shape"] = "features:1,32,80"
        with self.assertRaises(ContractViolation) as caught:
            plan(self.source, profile_id=wrong_shape["id"],
                 certified_profiles=[wrong_shape])
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PROFILE")

        with self.assertRaises(ContractViolation) as caught:
            self.certify(group="hifigan")
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PROFILE")

        changed = ctc_model()
        changed.graph.node[0].op_type = "Add"
        onnx.save(changed, self.source)
        with self.assertRaises(ContractViolation) as caught:
            self.certify()
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PROFILE")

    def test_missing_evidence_is_never_a_certified_profile(self):
        unverified = copy.deepcopy(self.profile)
        unverified["evidence"] = []
        with self.assertRaises(ContractViolation) as caught:
            plan(self.source, profile_id=unverified["id"],
                 certified_profiles=[unverified])
        self.assertEqual(caught.exception.code, "UNVERIFIED_PROFILE")

    def test_actual_compiler_result_controls_certified_status(self):
        report = self.certify()
        success = Path(self.temporary.name) / "success"
        failure = Path(self.temporary.name) / "failure"

        def fake_success(command, **kwargs):
            self.assertEqual(kwargs["env"]["ATC_HOST_ENV_CPU"], "aarch64")
            Path(str(success) + ".om").write_bytes(b"fake OM")
            return 0

        with patch("model_groups.check_installed_cann"):
            with patch("subprocess.call", side_effect=fake_success):
                self.assertEqual(execute(report, success), 0)
            with patch("subprocess.call", return_value=17):
                self.assertEqual(execute(report, failure), 17)
        passed = json.loads(Path(str(success) + ".group/result.json").read_text())
        failed = json.loads(Path(str(failure) + ".group/result.json").read_text())
        self.assertEqual(passed["certified_profile"]["status"], "compiled")
        self.assertEqual(failed["certified_profile"]["status"], "requires_atc_validation")
        self.assertFalse(failed["compiled"])

    def test_profile_does_not_change_unselected_group_behavior(self):
        ordinary = plan(self.source, group="ctc")
        self.assertEqual(ordinary["status"], "requires_atc_validation")
        self.assertNotIn("--profile", ordinary["conversion_command"])

    def test_certified_compile_uses_atc_from_versioned_toolkit(self):
        toolkit = Path(self.temporary.name) / "toolkit"
        info = toolkit / "x86_64-linux" / "ascend_toolkit_install.info"
        info.parent.mkdir(parents=True)
        info.write_text("version=8.0.0\n")
        inside = toolkit / "bin" / "atc"
        inside.parent.mkdir()
        inside.write_text("")
        outside = Path(self.temporary.name) / "other" / "atc"
        outside.parent.mkdir()
        outside.write_text("")
        with patch.dict(os.environ, {"ASCEND_TOOLKIT_HOME": str(toolkit)}), \
                patch("certified_profiles.platform.machine", return_value="x86_64"):
            with patch("certified_profiles.shutil.which", return_value=str(inside)):
                self.assertEqual(check_installed_cann("8.0.0"), "8.0.0")
            with patch("certified_profiles.shutil.which", return_value=str(outside)):
                with self.assertRaises(ContractViolation) as caught:
                    check_installed_cann("8.0.0")
                self.assertEqual(caught.exception.code, "TARGET_CANN")

    def test_text_encoder_unproven_shape_mode_preserves_interface_checks(self):
        onnx.save(variable_text_encoder(), self.source)
        roles = {"group": "text-encoder", "token_input": "tokens",
                 "primary_output": "hidden", "shape": "tokens:1,8;mask:8"}
        with self.assertRaises(ContractViolation) as caught:
            plan(self.source, **roles)
        self.assertEqual(caught.exception.code, "OUTPUT_SHAPE_UNPROVEN")
        report = plan(self.source, allow_unproven_shapes=True, **roles)
        self.assertTrue(report["direct_atc"])
        self.assertFalse(report["output_shape_proven"])
        self.assertEqual(report["token_input"], "tokens")

        bad = variable_text_encoder()
        bad.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 9
        onnx.save(bad, self.source)
        with self.assertRaises(ContractViolation) as caught:
            plan(self.source, allow_unproven_shapes=True, **roles)
        self.assertEqual(caught.exception.code, "OUTPUT_RELATION")


if __name__ == "__main__":
    unittest.main()
