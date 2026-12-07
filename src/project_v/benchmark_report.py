"""Compare verified benchmark attempts and replay late fusion on held-out rows."""

import socket
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from .artifacts import digest, read_json, write_json
from .collect import collect, phase_events
from .datasets import load_dataset
from .evaluation import evaluate
from .fusion import RULES
from .replay import load_fusion_model
from .registry import PLAINTEXT_PAIRED_ARMS, SECUREBOOST_PAIRED_ARMS, TRANSFER_ARMS
from .report import prediction_metrics
from .views import training_rows


def replay_rules(directory, spec, split, dataset):
    test, labels = training_rows(dataset, split["parts"]["test"])
    cases = digest(list(labels.sort_index().items()))
    rows = []
    for rule in read_json(directory / "fusion.json")["rules"]:
        fusion = load_fusion_model(directory, rule)
        blocks = {party: test.loc[:, model.feature_names_in_] for party, (_, model) in fusion.pipelines.items()}
        started = perf_counter()
        prediction = fusion.predict(blocks)
        elapsed = perf_counter() - started
        scores = prediction.loc[:, ["score_" + label for label in spec.dataset.classes]]
        scores.columns = spec.dataset.classes
        metrics, _ = evaluate(scores, labels, spec.dataset.classes)
        rows.append({"rule": rule, "metrics": metrics, "test_cases_sha256": cases,
                     "replay_inference_seconds": elapsed, "replay_host": socket.gethostname()})
    return rows


def comparison_key(spec):
    trainer = asdict(spec.trainer)
    trainer.pop("arm")
    trainer.pop("party", None)
    return digest([asdict(spec.dataset), asdict(spec.split), spec.repeat, trainer])


def search_work(directory):
    candidates = read_json(directory / "candidates.json")["candidates"]
    counts = Counter()
    for candidate in candidates:
        for fold in candidate["folds"]:
            for scoring in fold.get("parties", [fold]):
                counts["attempted_evaluations"] += 1
                counts["reused_evaluations"] += int(scoring.get("reused", False))
    return {"candidates": len(candidates), **counts,
            "new_evaluations": counts["attempted_evaluations"] - counts["reused_evaluations"]}


def summarize_run(spec, summary, datasets, data_root):
    row = {**summary, "dataset": spec.dataset.id, "family": spec.trainer.family,
           "seed": spec.repeat, "partition": asdict(spec.partition),
           "trainer": asdict(spec.trainer), "results": []}
    if row["status"] != "complete":
        return row
    directory = Path(summary["representative"])
    meta = read_json(directory / "run.json")
    split = read_json(directory / "split.json")
    row.update(split_sha256=split["ids_sha256"], protocol=meta.get("protocol"),
               communication=meta.get("communication"), communication_bytes=meta.get("communication_bytes"),
               host=meta.get("host"), host_memory_at_start=meta.get("host_memory_at_start"),
               phases=phase_events(directory))
    if (directory / "partition.json").is_file():
        row["partition_metrics"] = read_json(directory / "partition.json").get("metrics", {})
    if (directory / "winner.json").is_file():
        row["selection"] = read_json(directory / "winner.json")
        if (directory / "candidates.json").is_file():
            row["search_work"] = search_work(directory)
    if (directory / "pairing.json").is_file():
        row["pairing"] = read_json(directory / "pairing.json")
    if (directory / "fusion.json").is_file():
        bundle = read_json(directory / "fusion.json")
        row["fusion_rules"] = list(bundle["rules"])
        row["selected_fusion_rule"] = bundle.get("selected_rule")
        row["skipped_fusion_rules"] = bundle.get("skipped_rules", {})
        if data_root is None:
            row["quality_status"] = "requires_data_root"
        else:
            key = digest(asdict(spec.dataset))
            if key not in datasets:
                datasets[key] = load_dataset(spec.dataset, data_root)
            row["results"] = replay_rules(directory, spec, split, datasets[key])
    else:
        metrics, cases = prediction_metrics(directory, spec.dataset.classes, split)
        row["results"] = [{"rule": None, "metrics": metrics, "test_cases_sha256": cases}]
    return row


def compare(rows, specs):
    central = {comparison_key(specs[key]): key for key, row in rows.items() if row["arm"] == "central"}
    transfer = {(row["arm"], comparison_key(specs[key]), digest(row["partition"])): key
                for key, row in rows.items() if row["arm"] in TRANSFER_ARMS}
    transfer_for = {hpo: baseline for baseline, hpo in (PLAINTEXT_PAIRED_ARMS, SECUREBOOST_PAIRED_ARMS)}
    pairs = []
    for key, row in rows.items():
        if row["arm"] == "central":
            continue
        condition = comparison_key(specs[key])
        references = [("central", central.get(condition))]
        if row["arm"] in transfer_for:
            baseline_arm = transfer_for[row["arm"]]
            references.append((baseline_arm, transfer.get((baseline_arm, condition, digest(row["partition"])))))
        results = {item["rule"]: item for item in row["results"]}
        rules = row.get("fusion_rules", RULES) if row["arm"] == "party_local" and "party" not in row["trainer"] else (None,)
        for arm, reference in references:
            for rule in rules:
                result = results.get(rule)
                pair = {"run_id": key, "reference_id": reference, "reference_arm": arm, "rule": rule}
                reference_row = rows.get(reference)
                if reference_row is None:
                    pair["status"] = "reference_not_planned"
                elif result is None or not reference_row["results"]:
                    pair["status"] = "result_unavailable"
                else:
                    baseline, = reference_row["results"]
                    pairing = row.get("pairing")
                    ref_pairing = reference_row.get("pairing")
                    if ((row["split_sha256"], result["test_cases_sha256"]) !=
                            (reference_row["split_sha256"], baseline["test_cases_sha256"])):
                        pair["status"] = "incompatible_test_cases"
                    elif pairing and ((arm == "central" and pairing["central_run_id"] != reference)
                                      or (ref_pairing and any(pairing[field] != ref_pairing[field]
                                          for field in ("pair_id", "central_run_id", "central_winner_sha256",
                                                        "assignment_sha256", "folds_sha256", "protocol",
                                                        "protocol_parameters")))):
                        pair["status"] = "incompatible_pairing"
                    else:
                        pair.update(status="paired", **{
                            name: result["metrics"][name] - baseline["metrics"][name]
                            for name in ("macro_f1", "accuracy")
                        })
                pairs.append(pair)
    return pairs


def summarize_pairs(pairs, specs):
    groups = defaultdict(list)
    conditions = {}
    for pair in pairs:
        spec = asdict(specs[pair["run_id"]])
        del spec["repeat"]
        spec.update(reference_arm=pair["reference_arm"], rule=pair["rule"])
        key = digest(spec)
        conditions[key] = spec
        groups[key].append(pair)
    rows = []
    for key, group in sorted(groups.items()):
        valid = [pair for pair in group if pair["status"] == "paired"]
        status = dict(Counter(pair["status"] for pair in group))
        summary = {"condition": conditions[key], "expected_repeats": len(group),
                   "paired_repeats": len(valid), "status_counts": status, "deltas": {}}
        for name in ("macro_f1", "accuracy"):
            values = [pair[name] for pair in valid]
            summary["deltas"][name] = {"mean": mean(values) if values else None,
                                        "sample_sd": stdev(values) if len(values) > 1 else None}
        rows.append(summary)
    return rows


def render(path, report):
    rows, pairs = report["runs"], report["pairs"]
    counts = Counter(row["status"] for row in rows.values())
    labels = {key: str(i) for i, key in enumerate(rows, 1)}
    lines = ["# Benchmarkbericht", "",
             f"{counts['complete']} von {len(rows)} Läufen vollständig. "
             f"{counts['missing']} fehlen, {counts['conflict']} sind widersprüchlich.", "",
             "| Lauf | Datensatz | Modell | Seed | Arm / Fusionsregel | Partition | Macro-F1 | Accuracy |",
             "|---:|---|---|---:|---|---|---:|---:|"]
    for key, row in rows.items():
        for result in row["results"] or [None]:
            arm = row["arm"]
            if result and result["rule"]:
                arm += f" / {result['rule']}"
                if result["rule"] == row.get("selected_fusion_rule"):
                    arm += " (selektierter Predictor)"
            quality = (f"{result['metrics']['macro_f1']:.5f} | {result['metrics']['accuracy']:.5f}"
                       if result else f"{row.get('quality_status', row['status'])} | –")
            partition = row["partition"]
            condition = " / ".join(str(partition[key]) for key in
                                    ("strategy", "parties", "unit", "information_distribution") if key in partition)
            lines.append(f"| {labels[key]} | {row['dataset']} | {row['family']} | {row['seed']} | "
                         f"{arm} | {condition} | {quality} |")
    for key, row in rows.items():
        for rule, reason in row.get("skipped_fusion_rules", {}).items():
            lines.append(f"\nLauf {labels[key]}: `{rule}` übersprungen – {reason}.")
    lines.extend(["", "## Gepaarte Differenzen", "",
                  "| Lauf | Regel | Referenzlauf | Status | Δ Macro-F1 | Δ Accuracy |",
                  "|---:|---|---:|---|---:|---:|"])
    for pair in pairs:
        difference = f"{pair['macro_f1']:+.5f} | {pair['accuracy']:+.5f}" if pair["status"] == "paired" else "– | –"
        lines.append(f"| {labels[pair['run_id']]} | {pair['rule'] or '–'} | "
                     f"{labels.get(pair['reference_id'], '–')} | {pair['status']} | {difference} |")
    lines.extend(["", "## Differenzen über Wiederholungen", "",
                  "| Modell | Arm / Regel | Referenz | Partition | Paare | Mittleres Δ Macro-F1 | Mittleres Δ Accuracy |",
                  "|---|---|---|---|---:|---:|---:|"])
    for summary in report["pair_summaries"]:
        condition = summary["condition"]
        trainer, partition = condition["trainer"], condition["partition"]
        arm = trainer["arm"] + (f" / {condition['rule']}" if condition["rule"] else "")
        partition_label = " / ".join(str(partition[key]) for key in
                                      ("strategy", "parties", "unit", "information_distribution") if key in partition)
        deltas = [summary["deltas"][name]["mean"] for name in ("macro_f1", "accuracy")]
        formatted = " | ".join(f"{value:+.5f}" if value is not None else "–" for value in deltas)
        lines.append(f"| {trainer['family']} | {arm} | {condition['reference_arm']} | {partition_label} | "
                     f"{summary['paired_repeats']}/{summary['expected_repeats']} | {formatted} |")
    lines.extend(["", "## Laufzeit und Ressourcen", "",
                  "Fit und Inferenz sind getrennte Phasen. Der Fit eines kNN-Laufs umfasst einen etwaigen Indexaufbau. "
                  "Bei Fusion wird die Testinferenz im Bericht separat gemessen. Der JSON-Bericht enthält "
                  "Messhosts, Phasenereignisse, Hyperparameter, Partitionsdetails und vollständige Lauf-IDs.", "",
                  "| Lauf | Suche (s) | Neue / wiederverwendete Bewertungen | Fit (s) | Inferenz (s) | Test-Replay je Fusionsregel (s) | RSS-Zuwachs (Bytes) | Kommunikationsbytes |",
                  "|---:|---:|---:|---:|---:|---|---:|---:|"])
    for key, row in rows.items():
        if row["status"] != "complete":
            continue
        times = {event["phase"]: f"{event['wall_seconds']:.4f}" for event in row["phases"]}
        replay = ", ".join(f"{item['rule']} {item['replay_inference_seconds']:.4f}"
                           for item in row["results"] if "replay_inference_seconds" in item)
        memory = row.get("partition_metrics", {}).get("partition_memory_bytes")
        communication = row["communication_bytes"]
        work = row.get("search_work")
        evaluations = f"{work['new_evaluations']} / {work['reused_evaluations']}" if work else "–"
        lines.append(f"| {labels[key]} | {times.get('search', '–')} | {evaluations} | "
                     f"{times.get('fit', '–')} | {times.get('inference', '–')} | "
                     f"{replay or '–'} | {memory if memory is not None else '–'} | "
                     f"{communication if communication is not None else '–'} |")
    lines.extend(["", "– kennzeichnet einen fehlenden oder nicht anwendbaren Wert.", "",
                  "[Benchmarkdaten](benchmark_report.json) · [Verifizierte Versuche](collection.json)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def benchmark_report(runs, identity, manifest, inputs, output, data_root=None):
    collection = collect(runs, identity, manifest, inputs, output)
    datasets = {}
    rows = {summary["run_id"]: summarize_run(runs[summary["run_id"]], summary, datasets, data_root)
            for summary in collection["runs"]}
    pairs = compare(rows, runs)
    report = {"manifest_sha256": collection["manifest_sha256"], "runs": rows, "pairs": pairs,
              "pair_summaries": summarize_pairs(pairs, runs),
              "equivalent_partitions": collection["equivalent_partitions"]}
    write_json(output / "benchmark_report.json", report)
    path = output / "Benchmarkbericht.md"
    render(path, report)
    return path
