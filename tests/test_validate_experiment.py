import unittest

from scripts.validate_experiment import GROUPS, validate


def catalog():
    cases = []
    for group in GROUPS:
        for index in range(5):
            revision = f"{len(cases) + 1:040x}"
            cases.append({
                "id": f"{group}-{index}", "group": group,
                "split": "development" if index < 3 else "holdout",
                "revision": revision,
                "assets": [{"path": "model.onnx", "bytes": 1024,
                            "sha256": f"{len(cases) + 1:064x}",
                            "url": f"https://example.com/repo/resolve/{revision}/model.onnx"}],
            })
    return {"schema_version": 1, "cases": cases}


class ValidateExperimentTest(unittest.TestCase):
    def test_balanced_catalog(self):
        self.assertEqual(validate(catalog())["holdout"], 12)

    def test_size_limit(self):
        value = catalog()
        value["cases"][0]["assets"][0]["bytes"] = 2_000_000_001
        with self.assertRaisesRegex(ValueError, "size limit"):
            validate(value)

    def test_repeated_source(self):
        value = catalog()
        value["cases"][1]["assets"][0]["sha256"] = value["cases"][0]["assets"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "Duplicate ONNX source"):
            validate(value)


if __name__ == "__main__":
    unittest.main()
