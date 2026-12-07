"""Late fusion of named class probabilities from independently fitted parties."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .evaluation import evaluate, validate_probabilities


def align_scores(scores, ids, classes):
    if not ids.is_unique or len(ids) == 0:
        raise ValueError("Fusion requires nonempty, unique sample IDs")
    if not scores.index.is_unique or set(scores.index) != set(ids):
        raise ValueError("Party score IDs differ from the requested observations")
    if not scores.columns.is_unique or set(scores.columns) != set(classes):
        raise ValueError("Party score columns differ from the declared classes")
    aligned = scores.loc[ids, list(classes)]
    validate_probabilities(aligned, classes)
    return aligned


def predict_fusion(state, party_scores):
    members = state["members"]
    classes = state["classes"]
    weights = np.array([member["weight"] for member in members])
    if not len(weights) or np.any(weights < 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("Fusion weights must be nonnegative and sum to one")
    ids = party_scores[members[0]["party"]].index
    tables = [align_scores(party_scores[m["party"]], ids, classes).to_numpy() for m in members]
    rule = state["rule"]
    if rule == "stacking":
        from scipy.special import expit, softmax
        features = np.concatenate(tables, axis=1)
        logits = features @ np.asarray(state["coefficients"]).T + state["intercept"]
        if logits.shape[1] == 1:
            positive = expit(logits[:, 0])
            values = np.column_stack((1 - positive, positive))
        else:
            values = softmax(logits, axis=1)
        probabilities = np.zeros((len(ids), len(classes)))
        probabilities[:, state["meta_classes"]] = values
    elif rule == "dynamic_selection":
        cube = np.stack(tables, axis=1)
        predicted = cube.argmax(axis=2)
        competence = np.asarray(state["competence"])
        reliability = competence[np.arange(len(members)), predicted] * cube.max(axis=2)
        selected = np.argsort(-reliability, axis=1, kind="stable")[:, :state["dynamic_k"]]
        mask = np.zeros_like(reliability)
        np.put_along_axis(mask, selected, 1, axis=1)
        dynamic_weights = reliability * mask
        probabilities = (cube * dynamic_weights[:, :, None]).sum(axis=1) / dynamic_weights.sum(axis=1)[:, None]
    else:
        probabilities = np.average(tables, axis=0, weights=weights)
    return pd.DataFrame(probabilities, index=ids, columns=classes)


def optimize_weights(true_probabilities, equal):
    # Rows are observations. Only each party's probability of the true class
    # enters categorical log-loss. Clip zero probabilities for finite loss.
    floor = np.finfo(float).eps

    def objective(weights):
        mixed = true_probabilities @ weights
        clipped = np.maximum(mixed, floor)
        loss = -np.log(clipped).mean()
        gradient = -(true_probabilities.T @ ((mixed > floor) / clipped)) / len(mixed)
        return loss, gradient

    result = minimize(
        objective, equal, method="SLSQP", jac=True, bounds=[(0, 1)] * len(equal),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    weights = result.x
    if (not result.success or not np.isfinite(weights).all() or weights.min() < -1e-10
            or abs(weights.sum() - 1) > 1e-10):
        raise ValueError(f"Fusion weight optimization failed: {result.message}")
    weights = weights.clip(min=0)
    weights /= weights.sum()
    loss = float(objective(weights)[0])
    baseline = float(objective(equal)[0])
    if loss > baseline + 1e-10:
        raise ValueError("Optimized selection log-loss exceeds equal weighting")
    return weights, {
        "solver": "SLSQP", "converged": True, "message": str(result.message),
        "iterations": int(result.nit), "selection_log_loss": loss,
        "equal_selection_log_loss": baseline, "probability_floor": float(floor),
    }


def fit_fusion(party_scores, model_ids, labels, classes):
    if not party_scores or party_scores.keys() != model_ids.keys():
        raise ValueError("Each party score table requires a corresponding model ID")
    parties = sorted(party_scores)
    tables = [align_scores(party_scores[p], labels.index, classes) for p in parties]
    macro_f1 = [evaluate(table, labels, classes)[0]["macro_f1"] for table in tables]
    best = int(np.argmax(macro_f1))  # Sorted party IDs break exact ties.
    equal = np.full(len(parties), 1 / len(parties))
    target = pd.Index(classes).get_indexer(labels)
    true_probabilities = np.column_stack([
        table.to_numpy()[np.arange(len(labels)), target] for table in tables
    ])
    optimized, diagnostics = optimize_weights(true_probabilities, equal)

    def state(rule, active, weights):
        return {
            "rule": rule, "classes": list(classes), "members": [
                {"party": p, "model_id": model_ids[p], "weight": float(w)}
                for p, w in zip(active, weights, strict=True)
            ],
        }

    best_state = state("best_party", [parties[best]], [1.0])
    best_state["selection_macro_f1"] = [
        {"party": p, "macro_f1": score} for p, score in zip(parties, macro_f1, strict=True)
    ]
    learned_state = state("learned_weights", parties, optimized)
    learned_state["optimization"] = diagnostics
    return [best_state, state("equal_weights", parties, equal), learned_state]


BASE_RULES = ("best_party", "equal_weights", "learned_weights")
EXTENDED_RULES = ("top_k", "threshold", "forward_selection", "backward_elimination",
                  "exhaustive_selection", "diversity_selection", "stacking",
                  "dynamic_selection", "cost_aware")
RULES = BASE_RULES + EXTENDED_RULES
EXHAUSTIVE_MAX_PARTIES = 10


def fit_ensemble_candidates(party_scores, model_ids, labels, classes):
    """Fit all feasible rules on aligned held-out selection predictions.

    Subset searches use equal-weight probabilities, not mean individual F1.
    Cost is a normalized party-count proxy, not measured latency or bytes.
    """
    from itertools import combinations
    from sklearn.linear_model import LogisticRegression

    states = fit_fusion(party_scores, model_ids, labels, classes)
    parties = tuple(sorted(party_scores))
    n = len(parties)
    arrays = {p: align_scores(party_scores[p], labels.index, classes).to_numpy() for p in parties}
    target = pd.Index(classes).get_indexer(labels)
    cache = {}

    def score(subset):
        subset = tuple(sorted(subset))
        if subset not in cache:
            pred = np.mean([arrays[p] for p in subset], axis=0).argmax(axis=1)
            cm = np.bincount(len(classes) * target + pred,
                             minlength=len(classes)**2).reshape(len(classes), -1)
            denom = cm.sum(axis=0) + cm.sum(axis=1)
            cache[subset] = float(np.divide(2 * cm.diagonal(), denom,
                                          out=np.zeros(len(classes)), where=denom != 0).mean())
        return cache[subset]

    def choose(candidates, objective=score):
        return min((tuple(sorted(s)) for s in candidates),
                   key=lambda s: (-objective(s), len(s), s))

    def make(rule, subset, **details):
        subset = tuple(sorted(subset))
        return {"rule": rule, "classes": list(classes),
                "members": [{"party": p, "model_id": model_ids[p], "weight": 1 / len(subset)}
                            for p in subset], **details}

    ranking = sorted(parties, key=lambda p: (-score((p,)), p))
    top = choose(ranking[:k] for k in range(1, n + 1))
    states.append(make("top_k", top, k=len(top)))
    threshold = 0.9 * score((ranking[0],))
    states.append(make("threshold", [p for p in parties if score((p,)) >= threshold],
                       relative_threshold=0.9, threshold=threshold))

    forward = (ranking[0],)
    backward = parties
    while len(forward) < n:
        candidate = choose(forward + (p,) for p in parties if p not in forward)
        if score(candidate) <= score(forward):
            break
        forward = candidate
    while len(backward) > 1:
        candidate = choose(tuple(p for p in backward if p != removed) for removed in backward)
        if score(candidate) < score(backward):
            break
        backward = candidate
    states.extend([make("forward_selection", forward), make("backward_elimination", backward)])

    skipped = {}
    if n <= EXHAUSTIVE_MAX_PARTIES:
        exhaustive = choose(s for k in range(1, n + 1) for s in combinations(parties, k))
        states.append(make("exhaustive_selection", exhaustive, evaluated_subsets=2**n - 1))
    else:
        skipped["exhaustive_selection"] = f"Exact search limited to {EXHAUSTIVE_MAX_PARTIES} parties"

    errors = {p: arrays[p].argmax(axis=1) != target for p in parties}
    def diversity(subset):
        pairs = list(combinations(subset, 2))
        # Reward complementary errors, rather than disagreement alone.
        return float(np.mean([np.mean(errors[a] != errors[b]) for a, b in pairs])) if pairs else 0.0

    def greedy(objective):
        current = choose(((p,) for p in parties), objective)
        while len(current) < n:
            candidate = choose((current + (p,) for p in parties if p not in current), objective)
            if objective(candidate) <= objective(current):
                break
            current = candidate
        return current

    diverse = greedy(lambda s: score(s) + 0.05 * diversity(s))
    states.append(make("diversity_selection", diverse, diversity_weight=0.05,
                       error_disagreement=diversity(diverse)))
    cost = greedy(lambda s: score(s) - 0.05 * len(s) / n)
    states.append(make("cost_aware", cost, cost_weight=0.05, cost_proxy="fraction_of_parties",
                       normalized_cost=len(cost) / n))

    # Base models never saw these selection rows. Store the linear meta-model
    # as JSON coefficients, avoiding a separate executable model artifact.
    meta = LogisticRegression(max_iter=1000, random_state=0)
    meta.fit(np.concatenate([arrays[p] for p in parties], axis=1), target)
    states.append(make("stacking", parties, coefficients=meta.coef_.tolist(),
                       intercept=meta.intercept_.tolist(), meta_classes=meta.classes_.tolist()))

    # Class-conditional competence (smoothed precision) times confidence.
    competence = []
    for p in parties:
        predicted = arrays[p].argmax(axis=1)
        competence.append([(int(np.sum((predicted == c) & (target == c))) + 1) /
                           (int(np.sum(predicted == c)) + 2) for c in range(len(classes))])
    states.append(make("dynamic_selection", parties, competence=competence,
                       dynamic_k=max(1, (n + 1) // 2)))

    for state in states:
        probabilities = predict_fusion(state, party_scores)
        state["selection_ensemble_macro_f1"] = evaluate(probabilities, labels, classes)[0]["macro_f1"]
    return states, skipped
