import tempfile
import tomllib
import unittest
from pathlib import Path

from project_v.artifacts import read_json
from project_v.benchmark_report import benchmark_report
from project_v.config import parse_profile
from project_v.planning import read_manifest, write_manifest
from project_v.runner import execute
from project_v.fusion import RULES


DATA = Path(__file__).resolve().parents[1] / "examples" / "development"


class BenchmarkReport(unittest.TestCase):
    def test_fusion_is_paired_on_test_rows_and_unavailable_without_data(self):
        with (DATA / "comparison.toml").open("rb") as stream:
            raw = tomllib.load(stream)
        raw["trainer"] = {"family": "naive_bayes",
                          "arms": ["central", "party_local", "label_holder_local"]}
        raw["partition"]["partition_units"] = ["encoded_column"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            write_manifest(manifest, parse_profile(raw))
            runs, identity = read_manifest(manifest)
            for key, run in runs.items():
                if run.trainer.arm != "label_holder_local":
                    execute(key, run, identity, DATA, root)
            output = root / "report"
            benchmark_report(runs, identity, manifest, [root], output)
            report = read_json(output / "benchmark_report.json")
            fusion = next(row for row in report["runs"].values() if row["arm"] == "party_local")
            self.assertEqual(fusion["quality_status"], "requires_data_root")
            self.assertEqual(fusion["results"], [])
            path = benchmark_report(runs, identity, manifest, [root], output, DATA)
            self.assertTrue(path.is_file())
            report = read_json(output / "benchmark_report.json")
            central = next(row for row in report["runs"].values() if row["arm"] == "central")
            missing = next(row for row in report["runs"].values() if row["arm"] == "label_holder_local")
            self.assertEqual(missing["status"], "missing")
            paired = [row for row in report["pairs"] if row["status"] == "paired"]
            self.assertEqual({row["rule"] for row in paired}, set(RULES))
            fusion = report["runs"][fusion["run_id"]]
            for result in fusion["results"]:
                self.assertEqual(result["test_cases_sha256"], central["results"][0]["test_cases_sha256"])
                self.assertGreaterEqual(result["replay_inference_seconds"], 0)
            self.assertIsNone(fusion["communication_bytes"])
