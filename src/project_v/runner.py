import json
import os
import platform
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from threadpoolctl import threadpool_info

from .artifacts import cached_local_model, digest, publish_local_model, write_json
from .completion import central_reference, find_attempt, publish_completion
from .datasets import load_dataset
from .evaluation import evaluate, validate_probabilities
from .fusion import fit_ensemble_candidates
from .hardware import host_memory
from .planning import environment, run_id as planned_id
from .transfer import load_central_selection
from .partitions import prepare_partition
from .partition_cache import PartitionStatisticsCache
from .registry import PAIRED_ARMS, SECUREBOOST_ARMS, TRANSFER_ARMS, VERTICAL_ARMS, adapter_for
from .search import search_reference
from .specs import PartitionSpec, party_trainer, uses_search
from .splits import derive_seeds, get_or_create_split
from .trainers.vertical import fit_vertical
from .views import feature_rows, labels_for, raw_party_columns, training_rows


def git_commit():
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


@contextmanager
def phase(directory, run_id, name):
    start = time.perf_counter()
    cpu_start = time.process_time()
    event = {
        "run_id": run_id, "attempt_id": directory.name, "phase": name,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        yield
        event["status"] = "ok"
    except BaseException as exc:
        event.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        event.update(wall_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu_start)
        with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")


def save_party_fit(output, directory, adapter, trainer, block, labels, scaler, run, identity, model_seed):
    local_scaler = adapter.local_preparation(scaler, block.columns)
    spec = {
        "version": 1, "dataset": asdict(run.dataset), "fit_ids_sha256": digest(labels.index.tolist()),
        "environment": identity, "trainer": asdict(trainer), "model_seed": model_seed,
        "features": local_scaler.feature_names_in_.tolist(), "label_holder": run.partition.label_holder,
    }
    if spec["features"] != block.columns.tolist():
        spec["prepared_features"] = block.columns.tolist()
    fit_id = digest(spec)
    path = directory / "model.joblib"
    reused = cached_local_model(output, fit_id, path)
    if reused:
        model, _ = adapter.load_model(path)
    else:
        model = adapter.fit_local_model(trainer, model_seed, block, labels, local_scaler)
        adapter.save_model(model, run.dataset.classes, path)
        publish_local_model(output, fit_id, path)
    write_json(directory / "fit.json", {
        "fit_id": fit_id, "spec": spec, "reused": reused,
        "label_access": "holder" if trainer.party == spec["label_holder"] else "released_fit_labels",
    })
    return model, fit_id


def save_selection_scores(adapter, model, features, classes, party, fit_id, path):
    scores = adapter.predict_scores(model, features, classes)
    if not scores.index.equals(features.index):
        raise ValueError("Selection score IDs differ from the split")
    validate_probabilities(scores, classes)
    table = scores.add_prefix("score_")
    table.insert(0, "model_id", fit_id)
    table.insert(0, "party", party)
    table.to_csv(path, index_label="sample_id")
    return scores


def execute(run_id, run, identity, data_root, output, *, resume=False, ensure_dependencies=False):
    if environment() != identity:
        raise ValueError("Installed code or numerical environment differs from the manifest")
    if resume:
        existing = find_attempt(output, run_id, run, identity)
        if existing is not None:
            return existing[0]
    secureboost = run.trainer.arm in SECUREBOOST_ARMS
    if secureboost:
        from .trainers.secureboost import fit_secureboost, require_runtime
        require_runtime()
    directory = output / "runs" / run_id / uuid4().hex
    directory.mkdir(parents=True)
    seeds = derive_seeds(run.repeat)
    local = run.trainer.arm != "central"
    vertical = run.trainer.arm in VERTICAL_ARMS
    logistic = run.trainer.family == "logistic"
    protocol = None
    if secureboost:
        protocol = "fate_hetero_secureboost_standalone"
    elif vertical:
        family = "lr" if logistic else run.trainer.family
        protocol = f"vertical_{family}_plaintext"
    joint = run.trainer.arm == "party_local" and getattr(run.trainer, "party", None) is None
    adapter = adapter_for(run.trainer.family)
    model_path = directory / "model.joblib"
    write_json(directory / "run.json", {
        "run_id": run_id, "attempt_id": directory.name, "spec": asdict(run),
        "seeds": seeds, "environment": identity, "git_commit": git_commit(),
        "host": socket.gethostname(), "platform": platform.platform(), "cpu": platform.processor(),
        "host_memory_at_start": host_memory(),
        "logical_cpus": os.cpu_count(), "threadpools": threadpool_info(),
        "protocol": protocol,
        "communication": ("not_measured_fate_standalone" if secureboost else
                          "not_measured_local_simulation" if local else "not_applicable_central"),
    })
    with phase(directory, run_id, "preparation"):
        dataset = load_dataset(run.dataset, data_root)
        split = get_or_create_split(dataset, run.split, seeds, output)
        write_json(directory / "split.json", split)
        parts = split["parts"]
        X_fit, y_fit = training_rows(dataset, parts["fit"])
    trainer = run.trainer
    preprocessing = getattr(run.dataset, "preprocessing", None)
    stats_cache = PartitionStatisticsCache(output, asdict(run.dataset), identity) if local else None
    pairing = None
    if trainer.arm in PAIRED_ARMS:
        reference = central_reference(run)
        reference_id = planned_id(reference, identity)
        if resume or ensure_dependencies:
            execute(reference_id, reference, identity, data_root, output, resume=True)
        with phase(directory, run_id, "central_selection"):
            pairing = load_central_selection(output, reference_id, reference, identity, split, trainer)
            hpo_arm = "secureboost_hpo" if secureboost else "vertical_hpo"
            paired_run = replace(run, trainer=replace(trainer, arm=hpo_arm))
            pairing.update(pair_id=planned_id(paired_run, identity), variant=trainer.arm,
                           folds_sha256=digest(parts["folds"]), protocol=protocol,
                           protocol_parameters={})
            if trainer.arm in TRANSFER_ARMS:
                params = pairing["central_model_parameters"]
                trainer = replace(trainer, **params) if logistic else replace(trainer, parameters=params)
    searching = uses_search(trainer) and trainer.arm not in TRANSFER_ARMS
    if searching:
        with phase(directory, run_id, "search"):
            trainer = search_reference(run, adapter, seeds, X_fit, y_fit, parts["folds"], directory, run_id,
                                       stats_cache, output / "candidate-scores" if local and not (vertical or secureboost) else None)
    if local:
        with phase(directory, run_id, "partition"):
            mapping, blocks, scaler = prepare_partition(adapter, X_fit, run.partition, seeds["partition"],
                                                        preprocessing, y_fit, stats_cache, diagnose=True)
            manifest = mapping.manifest()
            manifest.update(dataset_id=run.dataset.id, dataset_version=run.dataset.version,
                            data_sha256=run.dataset.sha256, fit_ids_sha256=digest(parts["fit"]))
            write_json(directory / "partition.json", manifest)
            if pairing is not None:
                candidates = run.trainer.C if logistic else run.trainer.candidates
                model_parameters = ({"C": trainer.C, "max_iter": trainer.max_iter}
                                    if logistic else trainer.parameters)
                pairing.update(assignment_sha256=manifest["assignment_sha256"],
                               evaluated_candidates=len(candidates) if searching else 0,
                               model_parameters=model_parameters,
                               selection_table="candidates.json" if searching else pairing["central_selection_table"])
                write_json(directory / "pairing.json", pairing)
    with phase(directory, run_id, "fit"):
        if secureboost:
            model = fit_secureboost(trainer, blocks, y_fit, run.dataset.classes, mapping, scaler)
        elif vertical:
            model = fit_vertical(trainer, blocks, y_fit, run.dataset.classes, mapping, scaler, seeds["model"])
        elif local:
            party_models = {}
            for party in (range(run.partition.parties) if joint else [trainer.party]):
                individual = party_trainer(trainer, party, run.partition.label_holder)
                relative = Path("parties", str(party)) if joint else Path()
                destination = directory / relative
                destination.mkdir(parents=True, exist_ok=True)
                model, fit_id = save_party_fit(output, destination, adapter, individual, blocks[party],
                                               y_fit, scaler, run, identity, seeds["model"])
                party_models[party] = (model, fit_id, relative)
        else:
            model = adapter.fit_model(trainer, seeds["model"], X_fit, y_fit, preprocessing)
    if joint:
        with phase(directory, run_id, "selection_scores"):
            features = feature_rows(dataset, parts["selection"])
            party_scores = {}
            for party, (model, fit_id, relative) in party_models.items():
                filename = (relative / "scores.csv").as_posix()
                party_scores[party] = save_selection_scores(
                    adapter, model, features.loc[:, raw_party_columns(mapping, party)],
                    run.dataset.classes, party, fit_id, directory / filename,
                )
        with phase(directory, run_id, "fusion"):
            model_ids = {party: fit_id for party, (_, fit_id, _) in party_models.items()}
            labels = labels_for(dataset, parts["selection"])
            states, skipped = fit_ensemble_candidates(party_scores, model_ids, labels, run.dataset.classes)
            winner = min(states, key=lambda state: (-state["selection_ensemble_macro_f1"],
                                                    len(state["members"]), state["rule"]))
            write_json(directory / "fusion.json", {
                "version": 1, "run_id": run_id, "selection_ids_sha256": digest(parts["selection"]),
                "rules": {state["rule"]: state for state in states},
                "skipped_rules": skipped,
                "selected_rule": winner["rule"],
                "selection_criterion": "highest_selection_macro_f1_then_fewest_members_then_rule_name",
            })
    else:
        with phase(directory, run_id, "inference"):
            features = feature_rows(dataset, parts["test"])
            if vertical or secureboost:
                scores = model.predict_raw(features)
            else:
                if local:
                    features = features.loc[:, raw_party_columns(mapping, trainer.party)]
                scores = adapter.predict_scores(model, features, run.dataset.classes)
        with phase(directory, run_id, "evaluation"):
            metrics, predictions = evaluate(scores, labels_for(dataset, parts["test"]), run.dataset.classes)
        with phase(directory, run_id, "persistence"):
            if not local or vertical or secureboost:
                adapter.save_model(model, run.dataset.classes, model_path)
            write_json(directory / "metrics.json", metrics)
            predictions.to_csv(directory / "predictions.csv", index_label="sample_id")
    publish_completion(directory, run_id, run)
    return directory
