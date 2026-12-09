"""A category is complete only with independent real compilation evidence."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_certification_matrix import (
    case_environment, coverage, expected_assets_match, fetch_assets, sha256,
    verify_compilation,
)


def compilation_fixture(root):
    source = root / "source.onnx"
    source.write_bytes(b"source graph")
    prefix = root / "compiled"
    directory = Path(str(prefix) + ".group")
    directory.mkdir()
    candidate = directory / "model.onnx"
    candidate.write_bytes(b"prepared graph")
    artifact = Path(str(prefix) + ".om")
    artifact.write_bytes(b"real compiler output fixture")
    atc_artifact = root / "atc-model.om"
    atc_artifact.write_bytes(artifact.read_bytes())
    attempt_log = root / "attempt.log"
    attempt_log.write_text("ATC run success, welcome to the next use.\n")
    target = {"soc": "Ascend310B1", "cann": "8.0.0", "host_os": "linux",
              "host_cpu": "aarch64"}
    settings = {"SOC_VERSION": "Ascend310B1", "ATC_HOST_ENV_OS": "linux",
                "ATC_HOST_ENV_CPU": "aarch64", "ATC_INPUT_FORMAT": "ND",
                "ATC_PRECISION_MODE": "allow_fp32_to_fp16"}
    original = [{"path": str(source), "sha256": sha256(source)}]
    prepared = [{"path": str(candidate), "sha256": sha256(candidate)}]
    planned = {"model": str(source), "group": "hifigan", "input_shape": "mel:1,80,16",
               "source_assets": original, "target": target,
               "compile_environment": settings, "feature_input": "mel",
               "primary_output": "audio", "compiler_assets": [],
               "contract": {"definition_sha256": "a" * 64}}
    (directory / "plan.json").write_text(json.dumps(planned))
    result = {"group": "hifigan", "source_assets": original,
              "input_shape": planned["input_shape"], "target": target,
              "compile_environment": settings, "feature_input": "mel",
              "primary_output": "audio", "direct_atc": False,
              "compiler_assets": [], "contract": planned["contract"],
              "status": "compiled", "compiled": True,
              "prepared_assets": prepared,
              "artifact": {"path": str(artifact), "sha256": sha256(artifact)}}
    (directory / "result.json").write_text(json.dumps(result))
    command = ["atc", "--framework=5", f"--model={candidate}",
               "--soc_version=Ascend310B1", "--host_env_os=linux",
               "--host_env_cpu=aarch64", "--input_shape=mel:1,80,16",
               "--input_format=ND", "--precision_mode=allow_fp32_to_fp16"]
    report = {"source": str(candidate), "source_sha256": sha256(candidate),
              "source_assets": prepared, "input_shape": planned["input_shape"],
              "soc_version": "Ascend310B1", "status": "success",
              "output": str(artifact), "output_sha256": sha256(artifact),
              "auto_fallback": False, "successful_stage": "00-original",
              "attempts": [{"stage": "00-original", "model": str(candidate),
                            "command": command, "log": str(attempt_log),
                            "status": "success", "returncode": 0,
                            "atc_artifact": str(atc_artifact)}]}
    Path(str(prefix) + ".report.json").write_text(json.dumps(report))
    Path(str(prefix) + ".atc.log").write_text(
        "CANN version: 8.0.0\nSoC version: Ascend310B1\n"
        "Selected input shape: mel:1,80,16\n"
    )
    return prefix, planned


class CertificationMatrixTest(unittest.TestCase):
    def test_case_environment_uses_declared_settings_without_ambient_soc(self):
        target = {"soc": "Ascend310B1", "host_os": "linux", "host_cpu": "aarch64"}
        case = {"environment": {"ATC_INPUT_FORMAT": "ND",
                                "ATC_PRECISION_MODE": "allow_fp32_to_fp16"}}
        with patch.dict(os.environ, {"SOC_VERSION": "wrong",
                                  "ATC_FUSION_SWITCH_FILE": "/unrelated/fusion.json",
                                  "ATC_PRECISION_MODE": "must_keep_origin_dtype",
                                  "AUTO_FALLBACK": "1"}):
            selected = case_environment(case, target)
        self.assertNotIn("SOC_VERSION", selected)
        self.assertNotIn("ATC_FUSION_SWITCH_FILE", selected)
        self.assertEqual(selected["ATC_PRECISION_MODE"], "allow_fp32_to_fp16")
        self.assertEqual(selected["ATC_HOST_ENV_CPU"], "aarch64")
        self.assertEqual(selected["AUTO_FALLBACK"], "0")
        case["environment"]["SOC_VERSION"] = "Ascend310B1"
        self.assertEqual(case_environment(case, target)["SOC_VERSION"], "Ascend310B1")

    def test_successful_compilation_binds_source_candidate_shape_and_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            prefix, planned = compilation_fixture(Path(temporary))
            result, report = verify_compilation(prefix, planned)
            self.assertEqual(result["status"], "compiled")
            self.assertEqual(report["successful_stage"], "00-original")

    def test_mismatched_compilation_evidence_is_rejected(self):
        def different_source(prefix):
            path = Path(str(prefix) + ".report.json")
            report = json.loads(path.read_text())
            report["source"] = "/elsewhere/model.onnx"
            path.write_text(json.dumps(report))

        def different_shape(prefix):
            path = Path(str(prefix) + ".report.json")
            report = json.loads(path.read_text())
            report["input_shape"] = "mel:1,80,32"
            path.write_text(json.dumps(report))

        def different_host(prefix):
            path = Path(str(prefix) + ".report.json")
            report = json.loads(path.read_text())
            report["attempts"][0]["command"][5] = "--host_env_cpu=x86_64"
            path.write_text(json.dumps(report))

        def different_cann(prefix):
            Path(str(prefix) + ".atc.log").write_text("CANN version: 7.0.0\n")

        def changed_candidate(prefix):
            (Path(str(prefix) + ".group") / "model.onnx").write_bytes(b"changed")

        def changed_om(prefix):
            Path(str(prefix) + ".om").write_bytes(b"changed")

        for change in (different_source, different_shape, different_host,
                       different_cann, changed_candidate, changed_om):
            with self.subTest(change=change.__name__), tempfile.TemporaryDirectory() as temporary:
                prefix, planned = compilation_fixture(Path(temporary))
                change(prefix)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    verify_compilation(prefix, planned)

    def test_coverage_requires_two_structures_and_exporters_per_group(self):
        rows = [
            {"status": "compiled", "group": "ctc", "graph_signature": "graph-a",
             "exporter": "exporter-a"},
            {"status": "compiled", "group": "ctc", "graph_signature": "graph-b",
             "exporter": "exporter-a"},
        ]
        self.assertFalse(coverage(rows, 2)["ctc"]["complete"])
        rows[1]["exporter"] = "exporter-b"
        self.assertTrue(coverage(rows, 2)["ctc"]["complete"])
        rows[1]["status"] = "failed"
        self.assertFalse(coverage(rows, 2)["ctc"]["complete"])
        self.assertFalse(coverage(rows, 2)["vocos"]["complete"])

    def test_existing_assets_must_match_pinned_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            model = root / "models" / "test.onnx"
            model.parent.mkdir()
            model.write_bytes(b"pinned model")
            case = {"assets": [{"path": "models/test.onnx", "sha256": sha256(model)}]}
            fetch_assets(case, root, None)
            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                fetch_assets(case, root, None)
            self.assertEqual(model.read_bytes(), b"changed")

    def test_asset_paths_cannot_escape_root_and_external_weights_are_pinned(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            case = {"assets": [{"path": "../outside.onnx", "sha256": "0" * 64}]}
            with self.assertRaisesRegex(ValueError, "escapes asset root"):
                fetch_assets(case, root, None)
            case = {"asset_root": str(root), "assets": [
                {"path": "model.onnx", "sha256": "a" * 64},
                {"path": "model.weights", "sha256": "b" * 64},
            ]}
            report = {"source_assets": [
                {"path": str(root / "model.onnx"), "sha256": "a" * 64},
            ]}
            with self.assertRaisesRegex(ValueError, "external assets differ"):
                expected_assets_match(case, report)


if __name__ == "__main__":
    unittest.main()
