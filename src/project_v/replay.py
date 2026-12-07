"""Replay a fitted late-fusion rule on unlabeled, ID-indexed raw party blocks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .artifacts import digest, file_hash, read_json
from .fusion import predict_fusion
from .preprocessing import ColumnPreparation
from .registry import adapter_for


@dataclass
class FusionModel:
    state: dict
    pipelines: dict

    def predict(self, blocks):
        """Return predicted_label and named score columns in the first member's ID order."""
        scores = {}
        for party, (adapter, model) in self.pipelines.items():
            if party not in blocks:
                raise ValueError(f"Missing raw feature block for party {party}")
            block = blocks[party]
            columns = model.feature_names_in_.tolist()
            if not block.columns.is_unique or set(block.columns) != set(columns):
                raise ValueError(f"Unexpected raw feature columns for party {party}")
            if block.index.hasnans or not block.index.is_unique or block.empty:
                raise ValueError(f"Expected nonempty, unique sample IDs for party {party}")
            features = block.loc[:, columns]
            if not isinstance(model.steps[0][1], ColumnPreparation):
                features = features.astype(float)
                if not np.isfinite(features.to_numpy()).all():
                    raise ValueError(f"Expected finite raw features for party {party}")
            scores[party] = adapter.predict_scores(model, features, self.state["classes"])
        probabilities = predict_fusion(self.state, scores)
        result = probabilities.add_prefix("score_")
        result.insert(0, "predicted_label", probabilities.idxmax(axis=1))
        return result


def load_fusion_model(attempt, rule="selected"):
    """Load the active members of one rule from a trusted completed run directory."""
    attempt = Path(attempt)
    complete = read_json(attempt / "complete.json")

    def verified(name):
        path = attempt / name
        if file_hash(path) != complete["sha256"].get(name):
            raise ValueError(f"Fusion artifact checksum mismatch: {name}")
        return path

    bundle = read_json(verified("fusion.json"))
    if bundle["version"] != 1 or bundle["run_id"] != complete["run_id"]:
        raise ValueError("Unsupported or mismatched fusion bundle")
    if rule == "selected":
        rule = bundle.get("selected_rule")
    if rule not in bundle["rules"]:
        raise ValueError(f"Unknown fusion rule: {rule}")
    state = bundle["rules"][rule]
    pipelines = {}
    for member in state["members"]:
        party = member["party"]
        if type(party) is not int or party < 0 or party in pipelines:
            raise ValueError("Invalid party in fusion bundle")
        prefix = f"parties/{party}/"
        fit = read_json(verified(prefix + "fit.json"))
        spec = fit["spec"]
        if (member["model_id"] != fit["fit_id"] or fit["fit_id"] != digest(spec)
                or spec["trainer"]["party"] != party):
            raise ValueError(f"Model reference mismatch for party {party}")
        adapter = adapter_for(spec["trainer"]["family"])
        model, classes = adapter.load_model(verified(prefix + "model.joblib"))
        if set(classes) != set(state["classes"]) or model.feature_names_in_.tolist() != spec["features"]:
            raise ValueError(f"Model schema mismatch for party {party}")
        pipelines[party] = (adapter, model)
    if not pipelines:
        raise ValueError("Fusion rule has no members")
    return FusionModel(state, pipelines)
