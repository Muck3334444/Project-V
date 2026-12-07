import tempfile
import tomllib
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import pandas as pd

from project_v.artifacts import digest, file_hash, read_json
from project_v.benchmark_report import search_work
from project_v.config import load_profile, parse_profile
from project_v.datasets import load_dataset
from project_v.planning import read_manifest, write_manifest
from project_v.replay import load_fusion_model
from project_v.fusion import RULES, predict_fusion
from project_v.runner import execute
from project_v.trainers import sklearn as adapter
from project_v.views import labels_for


DATA = Path(__file__).resolve().parents[1] / "examples" / "development"


class EstimatorSearch(unittest.TestCase):
    def test_equal_partition_reuses_local_fold_scores_and_rejects_corrupt_cache(self):
        with (DATA / "comparison.toml").open("rb") as stream:
            raw = tomllib.load(stream)
        raw["trainer"] = {"family": "knn", "arm": "party_local",
                          "candidates": [{"n_neighbors": 3}, {"n_neighbors": 5}]}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            manifest = output / "matrix.json"
            write_manifest(manifest, parse_profile(raw))
            runs, identity = read_manifest(manifest)
            first, second = runs.items()
            with patch.object(adapter, "fit_local_model", wraps=adapter.fit_local_model) as fits:
                cold = execute(*first, identity, DATA, output)
                self.assertEqual(fits.call_count, 14)
                fits.reset_mock()
                warm = execute(*second, identity, DATA, output)
                self.assertEqual(fits.call_count, 0)
                self.assertEqual(search_work(cold)["new_evaluations"], 12)
                self.assertEqual(search_work(warm)["reused_evaluations"], 12)
                cold_winner = read_json(cold / "winner.json")["model_parameters"]
                self.assertEqual(read_json(warm / "winner.json")["model_parameters"], cold_winner)

                cached = next((output / "candidate-scores").glob("*.json"))
                cached.write_text("invalid cache", encoding="utf-8")
                retried = execute(*second, identity, DATA, output)
                self.assertEqual(fits.call_count, 1)
                self.assertEqual(search_work(retried)["new_evaluations"], 1)

    def test_manifest_roundtrip_and_prediction_failure_in_each_arm(self):
        with (DATA / "comparison.toml").open("rb") as stream:
            profile = tomllib.load(stream)
        profile["trainer"] = {
            "family": "knn", "arms": ["central", "label_holder_local", "party_local"],
            "parameters": {"p": 1}, "candidates": [{"n_neighbors": 1000}, {"n_neighbors": 3}],
        }
        profile["partition"]["partition_units"] = ["encoded_column"]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            manifest = output / "manifest.json"
            write_manifest(manifest, parse_profile(profile))
            runs, identity = read_manifest(manifest)
            self.assertEqual({run.trainer.arm for run in runs.values()},
                             {"central", "label_holder_local", "party_local"})
            for key, run in runs.items():
                attempt = execute(key, run, identity, DATA, output)
                rows = read_json(attempt / "candidates.json")["candidates"]
                self.assertIsNone(rows[0]["mean_macro_f1"])
                self.assertIsNotNone(rows[1]["mean_macro_f1"])
                winner = read_json(attempt / "winner.json")
                self.assertEqual(winner["candidate_index"], 1)
                self.assertEqual(winner["model_parameters"], {"n_neighbors": 3, "p": 1})
                self.assertEqual(execute(key, run, identity, DATA, output, resume=True), attempt)
                if run.trainer.arm == "party_local":
                    self.assertEqual(set(read_json(attempt / "fusion.json")["rules"]),
                                     set(RULES))


class PartySearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        manifest = self.output / "manifest.json"
        write_manifest(manifest, load_profile(DATA / "party-search.toml"))
        runs, self.identity = read_manifest(manifest)
        (self.run_id, self.spec), = runs.items()

    def execute_run(self):
        return execute(self.run_id, self.spec, self.identity, DATA, self.output)

    def test_shared_winner_fit_scope_and_selection_replay(self):
        with patch.object(adapter, "fit_local_model", wraps=adapter.fit_local_model) as fits, \
             patch("project_v.runner.labels_for", wraps=labels_for) as accessed_labels:
            attempt = self.execute_run()
        parts = read_json(attempt / "split.json")["parts"]
        self.assertEqual([call.args[1] for call in accessed_labels.call_args_list], [parts["selection"]])
        rows = read_json(attempt / "candidates.json")["candidates"]
        owners = read_json(attempt / "partition.json")["owners"]
        expected = [(party, row["C"], fold["fit"])
                    for row in rows for fold in parts["folds"] for party in range(2)]
        for row in rows:
            for fold in row["folds"]:
                self.assertEqual([p["party"] for p in fold["parties"]], [0, 1])
                self.assertEqual(fold["macro_f1"], mean(p["macro_f1"] for p in fold["parties"]))
            self.assertEqual(row["mean_macro_f1"], mean(f["macro_f1"] for f in row["folds"]))
        best = max(rows, key=lambda row: row["mean_macro_f1"])
        winner = read_json(attempt / "winner.json")
        self.assertEqual(winner["candidate_index"], best["index"])
        expected.extend((party, best["C"], parts["fit"]) for party in range(2))
        observed = []
        for call in fits.call_args_list:
            trainer, _, features, labels, _ = call.args
            self.assertEqual(features.index.tolist(), labels.index.tolist())
            self.assertEqual(set(features.columns), {c for c in owners if owners[c] == trainer.party})
            observed.append((trainer.party, trainer.C, features.index.tolist()))
        self.assertEqual(observed, expected)

        data = load_dataset(self.spec.dataset, DATA)
        checksums = read_json(attempt / "complete.json")["sha256"]
        for party in range(2):
            folder = attempt / "parties" / str(party)
            for name in ("fit.json", "scores.csv", "model.joblib"):
                self.assertEqual(checksums[f"parties/{party}/{name}"], file_hash(folder / name))
            record = read_json(folder / "fit.json")
            self.assertEqual(record["label_access"], "holder" if party == 0 else "released_fit_labels")
            model, classes = adapter.load_model(folder / "model.joblib")
            features = record["spec"]["features"]
            self.assertEqual(model.feature_names_in_.tolist(), features)
            self.assertEqual(model.steps[-1][1].C, best["C"])
            replay = adapter.predict_scores(model, data.X.loc[parts["selection"], features], classes)
            saved = pd.read_csv(folder / "scores.csv", dtype={"sample_id": str})
            self.assertEqual(saved.sample_id.tolist(), parts["selection"])
            self.assertEqual(saved.model_id.unique().tolist(), [record["fit_id"]])
            self.assertEqual(saved.party.unique().tolist(), [party])
            score_columns = ["score_" + c for c in self.spec.dataset.classes]
            self.assertEqual(saved.columns.tolist(), ["sample_id", "party", "model_id", *score_columns])
            np.testing.assert_allclose(saved[score_columns], replay, rtol=0, atol=1e-12)

        self.assertEqual(checksums["fusion.json"], file_hash(attempt / "fusion.json"))
        fusion = read_json(attempt / "fusion.json")
        self.assertEqual(fusion["selection_ids_sha256"], digest(parts["selection"]))
        self.assertEqual(fusion["run_id"], self.run_id)
        for rule in ("best_party", "equal_weights", "learned_weights"):
            state = fusion["rules"][rule]
            self.assertEqual(state["classes"], list(self.spec.dataset.classes))
            self.assertEqual(len(state["members"]), 1 if rule == "best_party" else 2)
            for member in state["members"]:
                fit = read_json(attempt / "parties" / str(member["party"]) / "fit.json")
                self.assertEqual(member["model_id"], fit["fit_id"])

    def test_fusion_replay_from_raw_blocks(self):
        attempt = self.execute_run()
        data = load_dataset(self.spec.dataset, DATA)
        ids = read_json(attempt / "split.json")["parts"]["selection"]
        rules = read_json(attempt / "fusion.json")["rules"]
        classes = list(self.spec.dataset.classes)
        columns = ["score_" + c for c in classes]
        blocks = {}
        saved = {}
        for party in range(2):
            folder = attempt / "parties" / str(party)
            features = read_json(folder / "fit.json")["spec"]["features"]
            blocks[party] = data.X.loc[ids, features]
            saved[party] = pd.read_csv(folder / "scores.csv", dtype={"sample_id": str}).set_index("sample_id")
        blocks[1] = blocks[1].iloc[::-1]
        for rule, state in rules.items():
            members = state["members"]
            model = load_fusion_model(attempt, rule)
            active = {m["party"]: blocks[m["party"]] for m in members}
            replay = model.predict(active).loc[ids]
            expected = predict_fusion(state, {m["party"]: saved[m["party"]].loc[ids, columns].set_axis(classes, axis=1) for m in members}).add_prefix("score_")
            np.testing.assert_allclose(replay[columns], expected, atol=1e-12, rtol=0)
            self.assertEqual(replay.predicted_label.tolist(),
                             [col.removeprefix("score_") for col in expected.idxmax(axis=1)])
        selected = load_fusion_model(attempt)
        self.assertEqual(selected.state["rule"], read_json(attempt / "fusion.json")["selected_rule"])
        equal = load_fusion_model(attempt, "equal_weights")
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            equal.predict({0: blocks[0], 1: blocks[1].iloc[:-1]})
        winner = rules["best_party"]["members"][0]["party"]
        other_path = attempt / "parties" / str(1 - winner) / "model.joblib"
        other_path.write_bytes(b"damaged")
        single = load_fusion_model(attempt, "best_party")
        new_case = blocks[winner].iloc[:1].set_axis(["new-id"])
        self.assertEqual(single.predict({winner: new_case}).index.tolist(), ["new-id"])
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_fusion_model(attempt, "equal_weights")

    def test_failure_of_one_party_excludes_candidate(self):
        original = adapter.fit_local_model

        def fail_first_candidate(spec, *args):
            if spec.party == 1 and spec.C == self.spec.trainer.C[0]:
                raise ValueError("party fit failed")
            return original(spec, *args)

        with patch.object(adapter, "fit_local_model", side_effect=fail_first_candidate):
            attempt = self.execute_run()
        first = read_json(attempt / "candidates.json")["candidates"][0]
        self.assertIsNone(first["mean_macro_f1"])
        for fold in first["folds"]:
            self.assertEqual([p["status"] for p in fold["parties"]], ["ok", "failed"])
        self.assertNotEqual(read_json(attempt / "winner.json")["candidate_index"], 0)
