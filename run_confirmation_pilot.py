"""Run a small frozen-LIF calibration experiment with known population risk."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from afdc import AFDCConfig, floor_correct_count  # noqa: E402
from experiment import build_evaluator, run_confirmed_afdc  # noqa: E402


SEARCH_GROUPS = 32
CONFIRMATION_GROUPS = 2048
TEST_GROUPS = 256
ALPHA = 0.05
CONFIG = AFDCConfig(n_agents=6, n_generations=9)


def make_recordings(weak_groups):
    """Four clips per group, with weak class-1 signals in vulnerable groups."""
    n_groups = len(weak_groups)
    labels = np.tile([0, 1, 0, 1], n_groups)
    signal = np.tile([
        [1.92, 0.75, 0.75, 0.75, 0.75, 0.75],
        [1.92, 0.75, 0.75, 0.75, 0.75, 0.75],
        [2.00, 0.65, 0.65, 0.65, 0.65, 0.65],
        [2.00, 0.65, 0.65, 0.65, 0.65, 0.65],
    ], (n_groups, 1)).astype(np.float32)
    weak_clips = np.repeat(weak_groups, 4) & (labels == 1)
    signal[weak_clips] = [1.03, 0, 0, 0, 0, 0]
    frames = np.zeros((labels.size, signal.shape[1], 2), dtype=np.float32)
    frames[np.arange(labels.size), :, labels] = signal
    return frames, labels


def run_case(seed, vulnerable_probability):
    rng = np.random.default_rng(seed)
    group_counts = (SEARCH_GROUPS, SEARCH_GROUPS, CONFIRMATION_GROUPS, TEST_GROUPS)
    weak_groups = rng.random(sum(group_counts)) < vulnerable_probability
    # The source population contains only strong-signal groups.
    weak_groups[:SEARCH_GROUPS] = False
    frames, labels = make_recordings(weak_groups)
    groups = np.repeat(np.arange(weak_groups.size), 4)
    source_idx, grouped_idx, confirmation_idx, test_idx = np.split(
        np.arange(labels.size), 4 * np.cumsum(group_counts[:-1])
    )

    identity = np.eye(2, dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    weights = (
        identity, bias, 2 * identity, bias, 2 * identity, bias,
        np.full(3, 0.8, dtype=np.float32), np.ones(3, dtype=np.float32),
    )
    checkpoint = np.full(6, 0.5)

    search_splits = {"source": source_idx, "target_grouped": grouped_idx}
    searches = {}
    for name, idx in search_splits.items():
        searches[name] = run_confirmed_afdc(
            frames, labels, weights, idx, confirmation_idx,
            seed=seed, cfg=CONFIG, groups=groups, alpha=ALPHA,
        )

    # Read the outer test and the two population support points after decisions.
    test = build_evaluator(frames, labels, weights, test_idx, cfg=CONFIG)
    support_frames, support_labels = make_recordings(np.array([False, True]))
    support = [
        build_evaluator(support_frames, support_labels, weights, np.arange(start, start + 4), cfg=CONFIG)
        for start in (0, 4)
    ]
    mixture = np.array([1 - vulnerable_probability, vulnerable_probability])
    base_test_spikes, base_test_correct, _ = test(checkpoint)
    base_population_spikes, base_population_correct = mixture @ np.array(
        [evaluate(checkpoint)[:2] for evaluate in support]
    )

    def evaluate_setting(z):
        test_spikes, test_correct, _ = test(z)
        population_spikes, population_correct = mixture @ np.array(
            [evaluate(z)[:2] for evaluate in support]
        )
        return {
            "z": z.tolist(),
            "test_drop": (base_test_correct - test_correct) / len(test_idx),
            "test_spike_reduction": 1 - test_spikes / base_test_spikes,
            "population_drop": float((base_population_correct - population_correct) / 4),
            "population_spike_reduction": float(1 - population_spikes / base_population_spikes),
        }

    rows = []
    for name, search in searches.items():
        idx = search_splits[name]
        checkpoint_correct = search.candidate.curve_correct[0]
        floor = floor_correct_count(checkpoint_correct, len(idx), CONFIG.delta)
        rows.append({
            "search_population": name,
            "search_vulnerable_groups": int(weak_groups[np.unique(groups[idx])].sum()),
            "search_floor_held": search.candidate.correct >= floor,
            "search_evaluations": search.candidate.n_evals,
            "confirmation": asdict(search.confirmation),
            "unconfirmed": evaluate_setting(search.candidate.z),
            "confirmed": evaluate_setting(search.selected_z),
        })
    return rows


def summarize(rows, key):
    drops = [row[key]["population_drop"] for row in rows]
    return {
        "runs": len(rows),
        "population_margin_violations": sum(drop > CONFIG.delta for drop in drops),
        "mean_population_accuracy_drop": float(np.mean(drops)),
        "mean_population_spike_reduction": float(
            np.mean([row[key]["population_spike_reduction"] for row in rows])
        ),
        "mean_test_accuracy_drop": float(np.mean([row[key]["test_drop"] for row in rows])),
        "mean_test_spike_reduction": float(np.mean([row[key]["test_spike_reduction"] for row in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "confirmation_pilot.json")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")

    results = {}
    for scenario, probability in (("unshifted", 0.0), ("participant_shift", 0.20)):
        runs = [{"seed": seed, "searches": run_case(seed, probability)} for seed in range(args.seeds)]
        summary = {}
        for population in ("source", "target_grouped"):
            rows = [row for run in runs for row in run["searches"] if row["search_population"] == population]
            summary[population] = {key: summarize(rows, key) for key in ("unconfirmed", "confirmed")}
            summary[population]["confirmed_candidates"] = sum(row["confirmation"]["accepted"] for row in rows)
        results[scenario] = {"target_vulnerable_group_probability": probability, "summary": summary, "runs": runs}
        print(f"{scenario}: {json.dumps(summary, indent=2)}")

    payload = {
        "dataset": "synthetic six-step, three-layer LIF recordings",
        "max_accuracy_drop": CONFIG.delta,
        "alpha": ALPHA,
        "search_groups_per_arm": SEARCH_GROUPS,
        "confirmation_groups": CONFIRMATION_GROUPS,
        "test_groups": TEST_GROUPS,
        "clips_per_group": 4,
        "optimizer_config": asdict(CONFIG),
        "scenarios": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
