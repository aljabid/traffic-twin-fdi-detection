from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from smart_city_security.evaluation.real_datasets import data_root
from smart_city_security.integration.fleet_scenario import FleetConfig, load_or_create
from smart_city_security.integration.response_policy import (
    REVOKED,
    SUSPENDED,
    WATCHED,
    Outcome,
    Policy,
    measure,
    simulate,
    weights,
)
from smart_city_security.integration.response_scores import (
    DISTURBANCES,
    KNOWN,
    START_RANGE_S,
    SUFFIX,
    UNSEEN,
    attacked_path,
    score_seed,
    starts_for,
)

EVIDENCE_SEED = 2
CALIBRATION_SEEDS = (2, 3, 4)
BUDGETS = (0.002, 0.005, 0.01, 0.02)
MAIN_BUDGET = 0.005
BIN_QUANTILES = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999)
FLAG_BUDGETS = (0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
COUNT_RULES = ((1, 1), (2, 3), (3, 3), (2, 5), (3, 5), (4, 5), (5, 5), (3, 10), (4, 10), (5, 10), (6, 10), (7, 10),
               (8, 10), (10, 10), (8, 20), (10, 20), (12, 20), (15, 20), (18, 20), (15, 30), (20, 30), (25, 30))
CUSUM_LIMITS = np.round(np.geomspace(2.0, 400.0, 40), 2)
FORGIVENESS = (1.0, 0.3, 0.1, 0.03)
CALIBRATION_SCHEDULES = ("graded", "onoff")
TWIN_PERIOD_S = 300
NAIVE = "first-flag-permanent"
CONDITIONS = tuple((t, r) for t in ("count", "cusum") for r in ("permanent", "temporary", "graduated"))
SECONDS = 3600


@dataclass(frozen=True, slots=True)
class EvidenceModel:
    edges: tuple[float, ...]
    values: tuple[float, ...]

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        safe = np.nan_to_num(scores, nan=-1.0)
        out = np.asarray(self.values)[np.searchsorted(self.edges, safe, side="right")]
        return np.where(np.isnan(scores), 0.0, out)

    @property
    def neutral_score(self) -> float:
        positive = [i for i, v in enumerate(self.values) if v > 0]
        return 1.0 if not positive or positive[0] == 0 else self.edges[positive[0] - 1]


def fit_evidence(honest: np.ndarray, attacked: np.ndarray, quantiles: Sequence[float] = BIN_QUANTILES) -> EvidenceModel:
    edges = np.unique(np.quantile(honest, quantiles))
    bins = len(edges) + 1
    h = np.bincount(np.searchsorted(edges, honest, side="right"), minlength=bins) + 1.0
    a = np.bincount(np.searchsorted(edges, attacked, side="right"), minlength=bins) + 1.0
    ratio = np.log(a / a.sum()) - np.log(h / h.sum())
    pools: list[list[float]] = []
    for value, weight in zip(ratio, h, strict=True):
        pools.append([float(value), float(weight), 1])
        while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
            v2, w2, n2 = pools.pop()
            v1, w1, n1 = pools.pop()
            pools.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    values = [v for v, _, n in pools for _ in range(int(n))]
    return EvidenceModel(tuple(map(float, edges)), tuple(values))


def exact(scores: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.round(scores.astype(float), 6)
    return out


def load_clean(seed: int) -> np.ndarray:
    data = load_or_create(FleetConfig(seed=seed))
    with np.load(data_root() / "fleet" / f"clean_scores_seed{seed}{SUFFIX}.npz") as stored:
        scores = exact(stored["scores"])
    order = np.lexsort((data["device"], data["time"]))
    out = np.full((SECONDS, 100), np.nan)
    out[data["time"][order].astype(int), data["device"][order].astype(int)] = scores
    return out


def load_attacked(seed: int, attack: str, schedule: str, tag: str = "") -> dict[str, np.ndarray]:
    with np.load(attacked_path(seed, attack, schedule, tag)) as stored:
        return {k: exact(stored[k]) if k == "scores" else stored[k] for k in stored.files}


def compromised_mask(seed: int) -> np.ndarray:
    mask = np.zeros((SECONDS, 100), dtype=bool)
    for device, start in starts_for(seed).items():
        mask[start:, device] = True
    return mask


@dataclass(frozen=True, slots=True)
class Setting:

    policy: Policy
    flag_threshold: float = 1.0

    def evidence(self, scores: np.ndarray, model: EvidenceModel) -> np.ndarray:
        if self.policy.trigger == "cusum":
            return model(scores)
        return np.where(np.isnan(scores), 0.0, scores >= self.flag_threshold)


def candidates(trigger: str, response: str, honest: np.ndarray) -> list[Setting]:
    if trigger == "cusum":
        return [Setting(Policy(trigger, response, limit=float(limit), forgiveness=f))
                for f in FORGIVENESS for limit in CUSUM_LIMITS]
    thresholds = sorted({float(np.quantile(honest, 1.0 - b)) for b in FLAG_BUDGETS})
    return [Setting(Policy(trigger, response, limit=float(k), window=n), threshold)
            for threshold in thresholds for k, n in COUNT_RULES]


def honest_loss(setting: Setting, model: EvidenceModel, clean: np.ndarray) -> float:
    nobody = np.zeros(clean.shape, dtype=bool)
    outcome = simulate(setting.policy, setting.evidence(clean, model), nobody)
    return float(measure(outcome, nobody, nobody)["honest_service_loss"])


def _admissible(job: tuple[tuple[str, str], np.ndarray, np.ndarray, EvidenceModel, np.ndarray, np.ndarray, np.ndarray],
                ) -> list[tuple[Setting, float, float]]:
    (trigger, response), clean, honest, model, scores, falsified, mask = job
    rows = []
    for setting in candidates(trigger, response, honest):
        loss = honest_loss(setting, model, clean)
        if loss <= max(BUDGETS):
            outcome = simulate(setting.policy, setting.evidence(scores, model), mask)
            rows.append((setting, loss, float(measure(outcome, mask, falsified)["exposure"])))
    return rows


def calibrate(clean: np.ndarray, honest: np.ndarray, model: EvidenceModel, attacked: list[dict[str, np.ndarray]],
              masks: list[np.ndarray], jobs: int = 3) -> dict[str, dict[str, Any]]:
    mask = np.hstack(masks)
    bad = mask.any(axis=0)
    data = (clean, honest, model, np.hstack([a["scores"] for a in attacked])[:, bad],
            np.hstack([a["attacked"] for a in attacked])[:, bad], mask[:, bad])
    with ProcessPoolExecutor(jobs) as pool:
        found = list(pool.map(_admissible, [(condition, *data) for condition in CONDITIONS]))
    chosen: dict[str, dict[str, Any]] = {str(b): {} for b in BUDGETS}
    for (trigger, response), rows in zip(CONDITIONS, found, strict=True):
        for budget in BUDGETS:
            inside = [r for r in rows if r[1] <= budget]
            if inside:
                best = min(inside, key=lambda r: (r[2], r[1]))
                chosen[str(budget)][f"{trigger}-{response}"] = {
                    "setting": best[0], "calibration_loss": best[1], "calibration_exposure": best[2]}
    return chosen


def twin_error(speed: np.ndarray, weight: np.ndarray, edge: np.ndarray, truth: np.ndarray, *,
               period: int = TWIN_PERIOD_S) -> np.ndarray:
    seconds, roads = truth.shape
    periods = seconds // period
    used = (weight > 0) & (edge >= 0) & np.isfinite(speed)
    used[periods * period:] = False
    t, d = np.nonzero(used)
    cell = (t // period) * roads + edge[t, d]
    total = np.bincount(cell, weights=weight[t, d], minlength=periods * roads)
    moved = np.bincount(cell, weights=weight[t, d] * speed[t, d], minlength=periods * roads)
    parts = truth[: periods * period].reshape(periods, period, roads)
    known = np.isfinite(parts).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        seen = (moved / total).reshape(periods, roads)
        real = np.where(np.isfinite(parts), parts, 0.0).sum(axis=1) / known
    out: np.ndarray = seen - real
    return out


def after_start(error: np.ndarray) -> np.ndarray:
    return error[START_RANGE_S[1] // TWIN_PERIOD_S:]


def evaluate(setting: Setting, model: EvidenceModel, runs: list[dict[str, np.ndarray]], masks: list[np.ndarray],
             pass_compromised: float = 0.0) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    width = masks[0].shape[1]
    outcome = simulate(setting.policy, setting.evidence(np.hstack([r["scores"] for r in runs]), model),
                       np.hstack(masks), pass_compromised=pass_compromised)
    rows, states = [], []
    for k, (run, mask) in enumerate(zip(runs, masks, strict=True)):
        part = slice(k * width, (k + 1) * width)
        own = Outcome(outcome.states[:, part], outcome.challenges[part], outcome.handshakes[part])
        rows.append(measure(own, mask, run["attacked"]))
        states.append(own.states)
    return rows, states


def summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, Any] = {}
    for k in rows[0]:
        if k != "median_delay_s":
            values = np.asarray([r[k] for r in rows], dtype=float)
            values = values[~np.isnan(values)]
            out[k] = {"mean": float(values.mean()) if len(values) else None,
                      "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    for k in ("exposure", "honest_service_loss"):
        if k in out:
            out[k]["runs"] = [float(r[k]) for r in rows]
    if "median_delay_s" in rows[0]:
        out["median_delay_s"] = {"median": float(np.median([r["median_delay_s"] for r in rows]))}
    return out


def evasion_limit(setting: Setting, model: EvidenceModel) -> float:
    return setting.flag_threshold if setting.policy.trigger == "count" else model.neutral_score


def evasion_tag(limit: float) -> str:
    return f"_below{round(limit * 1e5):06d}"


def road_matrices(seed: int) -> tuple[np.ndarray, np.ndarray]:
    data = load_or_create(FleetConfig(seed=seed))
    edge = np.full((SECONDS, 100), -1, dtype=int)
    edge[data["time"].astype(int), data["device"].astype(int)] = data["edge"].astype(int)
    return edge, data["true_edge_speed"].astype(float)


def twin_row(job: tuple[int, str, str, str, Setting | None, EvidenceModel]) -> dict[str, float]:
    seed, attack, schedule, tag, setting, model = job
    run = load_attacked(seed, attack, schedule, tag)
    mask = compromised_mask(seed)
    edge, truth = road_matrices(seed)
    if setting is None:
        weight = np.ones(mask.shape)
    else:
        weight = weights(evaluate(setting, model, [run], [mask])[1][0])
    error = after_start(twin_error(run["speed"].astype(float), weight, edge, truth))
    return describe_error(error, truth, undisturbed_error(seed))


def undisturbed_error(seed: int) -> np.ndarray:
    data = load_or_create(FleetConfig(seed=seed))
    edge, truth = road_matrices(seed)
    speed = np.full(edge.shape, np.nan)
    speed[data["time"].astype(int), data["device"].astype(int)] = data["reported_speed"]
    return after_start(twin_error(speed, np.ones(edge.shape), edge, truth))


def describe_error(error: np.ndarray, truth: np.ndarray, undisturbed: np.ndarray) -> dict[str, float]:
    known = error[np.isfinite(error)]
    change = (error - undisturbed)[np.isfinite(error - undisturbed)]
    with_traffic = np.isfinite(truth).reshape(-1, TWIN_PERIOD_S, truth.shape[1]).any(axis=1)
    if not len(change):
        return {"change_kmh": float("nan"), "p95_change_kmh": float("nan"), "shift_kmh": float("nan"),
                "mean_error_kmh": float("nan"), "roads_with_data": 0.0}
    return {"change_kmh": float(np.abs(change).mean()), "p95_change_kmh": float(np.percentile(np.abs(change), 95)),
            "shift_kmh": float(change.mean()), "mean_error_kmh": float(np.abs(known).mean()),
            "roads_with_data": float(len(known) / after_start(with_traffic).sum())}


def after_gap(scores: np.ndarray) -> np.ndarray:
    missing = np.isnan(scores)
    out = np.zeros(scores.shape, dtype=bool)
    out[1:] = missing[:-1] & ~missing[1:]
    return out


def disturbed_honest(setting: Setting, model: EvidenceModel, seeds: Sequence[int], kind: str | None,
                     gap_rule: bool) -> dict[str, float]:
    suspended, revoked, lost, sent = [], [], 0, 0
    for seed in seeds:
        scores = load_clean(seed) if kind is None else load_attacked(seed, "honest", kind)["scores"]
        starts = starts_for(seed)
        part = scores[:, list(starts)]
        gap = after_gap(part) & gap_rule
        evidence = np.where(gap, 0.0, setting.evidence(part, model))
        states = simulate(setting.policy, evidence, np.zeros(part.shape, dtype=bool)).states
        for k, start in enumerate(starts.values()):
            period = slice(start, start + 900)
            suspended.append((states[period, k] >= SUSPENDED).any())
            revoked.append((states[period, k] == REVOKED).any())
            arrived = ~np.isnan(part[period, k])
            lost += int((arrived & ((states[period, k] > WATCHED) | gap[period, k])).sum())
            sent += int(arrived.sum())
    return {"suspended": float(np.mean(suspended)), "revoked": float(np.mean(revoked)),
            "received_but_unused": lost / sent, "devices": len(suspended)}


def calibrated() -> tuple[EvidenceModel, dict[str, dict[str, Any]]]:
    path = data_root() / "fleet" / f"calibration{SUFFIX}.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        model = EvidenceModel(tuple(stored["edges"]), tuple(stored["values"]))
        return model, {b: {n: {**i, "setting": Setting(Policy(**i["setting"]["policy"]), i["setting"]["flag_threshold"])}
                           for n, i in c.items()} for b, c in stored["chosen"].items()}
    evidence_clean = load_clean(EVIDENCE_SEED)
    honest = evidence_clean[~np.isnan(evidence_clean)]
    graded = [load_attacked(EVIDENCE_SEED, a, "graded") for a in KNOWN]
    model = fit_evidence(honest, np.concatenate([g["scores"][g["attacked"]] for g in graded]))
    clean = np.hstack([load_clean(s) for s in CALIBRATION_SEEDS])
    cases = [(s, a, c) for s in CALIBRATION_SEEDS for a in KNOWN for c in CALIBRATION_SCHEDULES]
    runs, masks = [load_attacked(*case) for case in cases], [compromised_mask(case[0]) for case in cases]
    chosen = calibrate(clean, honest, model, runs, masks)
    path.write_text(json.dumps({"edges": model.edges, "values": model.values, "chosen": {
        b: {n: {**i, "setting": asdict(i["setting"])} for n, i in c.items()} for b, c in chosen.items()}}, indent=1),
        encoding="utf-8")
    return model, chosen


def naive_setting() -> Setting:
    scores = load_clean(EVIDENCE_SEED)
    return Setting(Policy("count", "permanent", limit=1, window=1), float(np.nanquantile(scores, 0.99)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--schedules", nargs="+", default=["steady", "onoff", "graded"])
    parser.add_argument("--evasive-seeds", type=int, nargs="*", default=[],
                        help="runs with an attacker that knows the limit of each policy; scored here if missing")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", default="results/ml/response-policies.json")
    args = parser.parse_args(argv)
    model, chosen = calibrated()
    chosen[str(MAIN_BUDGET)][NAIVE] = {"setting": naive_setting(), "calibration_loss": None, "calibration_exposure": None}
    main_settings = {n: i["setting"] for n, i in chosen[str(MAIN_BUDGET)].items()}
    attacks = (*KNOWN, *UNSEEN)

    if args.evasive_seeds:
        limits = sorted({evasion_limit(s, model) for n, s in main_settings.items() if n != NAIVE})
        todo = [(a, "evasive", limit - 1e-9, evasion_tag(limit)) for limit in limits for a in attacks]
        with ProcessPoolExecutor(args.jobs) as pool:
            for future in [pool.submit(score_seed, s, todo) for s in args.evasive_seeds]:
                future.result()

    test_clean = np.hstack([load_clean(s) for s in args.test_seeds])
    test_masks = [compromised_mask(s) for s in args.test_seeds]
    report: dict[str, Any] = {
        "experiment": "response_policies", "generated_at": datetime.now(UTC).isoformat(),
        "evidence": asdict(model), "neutral_score": model.neutral_score, "main_budget": MAIN_BUDGET,
        "calibration_seeds": CALIBRATION_SEEDS, "test_seeds": args.test_seeds, "evasive_seeds": args.evasive_seeds,
        "budgets": {},
    }
    for budget, conditions in chosen.items():
        report["budgets"][budget] = {name: {
            "policy": asdict(item["setting"].policy), "flag_threshold": item["setting"].flag_threshold,
            "calibration_loss": item["calibration_loss"], "calibration_exposure": item["calibration_exposure"],
            "test_loss_without_attack": honest_loss(item["setting"], model, test_clean), "attacks": {},
        } for name, item in conditions.items()}
    for schedule in args.schedules:
        for attack in attacks:
            test = [load_attacked(s, attack, schedule) for s in args.test_seeds]
            for budget, conditions in chosen.items():
                for name, item in conditions.items():
                    for q in (0.0, 1.0) if item["setting"].policy.response == "graduated" else (0.0,):
                        rows = evaluate(item["setting"], model, test, test_masks, q)[0]
                        report["budgets"][budget][name]["attacks"].setdefault(f"{attack}/{schedule}", {})[str(q)] = (
                            summary(rows))
            print(f"{attack} {schedule}", flush=True)
    block = report["budgets"][str(MAIN_BUDGET)]
    evasive_masks = [compromised_mask(s) for s in args.evasive_seeds]
    for name, setting in main_settings.items():
        block[name]["honest_devices_in_trouble"] = {
            f"{kind or 'none'}{'/gap rule' if rule else ''}": disturbed_honest(setting, model, args.test_seeds, kind, rule)
            for kind in (None, *DISTURBANCES) for rule in (False, True)}
        for attack in attacks if args.evasive_seeds and name != NAIVE else ():
            tag = evasion_tag(evasion_limit(setting, model))
            runs = [load_attacked(s, attack, "evasive", tag) for s in args.evasive_seeds]
            for q in (0.0, 1.0) if setting.policy.response == "graduated" else (0.0,):
                block[name]["attacks"].setdefault(f"{attack}/evasive", {})[str(q)] = {
                    **summary(evaluate(setting, model, runs, evasive_masks, q)[0]),
                    "strength": float(np.mean([r["strength"] for r in runs]))}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    jobs: dict[tuple[str, str], list[Any]] = {}
    for label, accepted in (("accept everything", None), *main_settings.items()):
        for attack in attacks:
            for schedule in ("steady", "graded"):
                jobs[label, f"{attack}/{schedule}"] = [(s, attack, schedule, "", accepted, model) for s in args.test_seeds]
        if accepted is not None and args.evasive_seeds and label != NAIVE:
            tag = evasion_tag(evasion_limit(accepted, model))
            for attack in attacks:
                jobs[label, f"{attack}/evasive"] = [(s, attack, "evasive", tag, accepted, model) for s in args.evasive_seeds]
    flat = [job for group in jobs.values() for job in group]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = iter(list(pool.map(twin_row, flat, chunksize=4)))
    twin: dict[str, Any] = {}
    for (label, case), group in jobs.items():
        rows = [next(results) for _ in group]
        twin.setdefault(label, {})[case] = {**summary(rows), "runs": [r["change_kmh"] if r["roads_with_data"] else None for r in rows]}
    report["twin_error"] = twin
    report["twin_error_without_attack"] = summary([clean_twin_error(s) for s in args.test_seeds])
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(output)
    return 0


def clean_twin_error(seed: int) -> dict[str, float]:
    error = undisturbed_error(seed)
    return describe_error(error, road_matrices(seed)[1], error)


if __name__ == "__main__":
    raise SystemExit(main())
