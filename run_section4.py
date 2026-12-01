"""Prepare data, train the frozen checkpoint, and run the 30-seed searches.

The test split is read only after a search has returned. Training reads the
fit split only. Search evaluations read the validation split only.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from afdc import AFDCConfig  # noqa: E402
from data import prepare_dvs_archives, prepare_nmnist  # noqa: E402
from experiment import (  # noqa: E402
    HIDDEN,
    METHODS,
    N_RUNS,
    build_evaluator,
    load_split,
    result_to_dict,
    run_one,
    train_checkpoint,
    _load_weights,
)

DATA = ROOT / "data"
PROCESSED = DATA / "processed"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"

MD5 = {
    "nmnist_train.zip": "20959b8e626244a1b502305a9e6e2031",
    "nmnist_test.zip": "69ca8762b2fe404d9b9bad1103e97832",
    "dvs_train.tar.gz": "3a8f0d4120a166bac7591f77409cb105",
    "dvs_test.tar.gz": "56070e45dadaa85fff82e0fbfbc06de5",
}

GATES = {"nmnist": 0.80, "dvs": 0.40}


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_md5(path: Path):
    expected = MD5[path.name]
    found = md5_file(path)
    if found != expected:
        raise RuntimeError(f"{path.name} md5 {found} does not match {expected}")


def _find_named(root: Path, name: str) -> Path:
    direct = root / name
    if direct.is_dir():
        return direct
    matches = [p for p in root.rglob(name) if p.is_dir()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {name} directory under {root}, found {len(matches)}")
    return matches[0]


def prepare(dataset: str):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if dataset == "nmnist":
        require_md5(DATA / "nmnist_train.zip")
        require_md5(DATA / "nmnist_test.zip")
        dest = DATA / "nmnist"
        if not (dest / "Train").is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(DATA / "nmnist_train.zip") as archive:
                archive.extractall(dest)
            with zipfile.ZipFile(DATA / "nmnist_test.zip") as archive:
                archive.extractall(dest)
        train = _find_named(dest, "Train")
        test = _find_named(dest, "Test")
        root = train.parent
        if test.parent != root:
            raise RuntimeError("N-MNIST Train and Test are not siblings")
        meta = prepare_nmnist(root, PROCESSED)
    elif dataset == "dvs":
        require_md5(DATA / "dvs_train.tar.gz")
        require_md5(DATA / "dvs_test.tar.gz")
        meta = prepare_dvs_archives(DATA / "dvs_train.tar.gz", DATA / "dvs_test.tar.gz", PROCESSED)
    else:
        raise SystemExit(f"Unknown dataset {dataset}")
    print(json.dumps(meta, indent=2))
    return meta


def train(dataset: str):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    out = CHECKPOINTS / f"{dataset}.npz"
    summary = train_checkpoint(PROCESSED, dataset, out)
    print(json.dumps(summary, indent=2))
    if summary["val_accuracy"] < GATES[dataset]:
        raise RuntimeError(
            f"{dataset} validation accuracy {summary['val_accuracy']:.4f} is below "
            f"the pre-set gate {GATES[dataset]}. The search was not started."
        )
    return summary


def _checkpoint_record(weights, frames, labels, val_idx, test_frames, test_labels):
    val_eval = build_evaluator(frames, labels, weights, val_idx)
    z0 = np.full(val_eval.dim, 0.5)
    spikes, correct, sop = val_eval(z0)
    test_eval = build_evaluator(test_frames, test_labels, weights, np.arange(len(test_labels)))
    test_spikes, test_correct, test_sop = test_eval(z0)
    cfg = AFDCConfig()
    from afdc import floor_correct_count

    floor = floor_correct_count(correct, val_eval.n_examples, cfg.delta)
    record = {
        "spikes": int(spikes),
        "correct": int(correct),
        "sop": int(sop),
        "test_spikes": int(test_spikes),
        "test_correct": int(test_correct),
        "test_sop": int(test_sop),
        "floor_correct": int(floor),
        "n_val": int(val_eval.n_examples),
        "n_test": int(test_eval.n_examples),
    }
    return val_eval, test_eval, record


def search(dataset: str, methods=None):
    weights, _ = _load_weights(CHECKPOINTS / f"{dataset}.npz")
    frames, labels, _, val_idx, test_frames, test_labels, _ = load_split(PROCESSED, dataset)
    val_eval, test_eval, checkpoint = _checkpoint_record(weights, frames, labels, val_idx, test_frames, test_labels)
    cfg = AFDCConfig()
    expected = cfg.n_agents * (cfg.n_generations + 1)
    if expected != 620:
        raise RuntimeError(f"Budget is {expected}, not the 620 evaluations fixed in Section 3")
    selected = tuple(methods) if methods else METHODS
    for method in selected:
        for seed in range(N_RUNS):
            out = RESULTS / dataset / method / f"seed{seed:02d}.json"
            if out.exists():
                prior = json.loads(out.read_text())
                if prior.get("n_evals") == expected and prior.get("floor_held") is True:
                    continue
            started = time.perf_counter()
            rng_result = run_one(method, val_eval, seed, cfg)
            elapsed = time.perf_counter() - started
            if rng_result.n_evals != expected:
                raise RuntimeError(f"{method} seed {seed} used {rng_result.n_evals} evaluations")
            if rng_result.curve_spikes[0] != checkpoint["spikes"]:
                raise RuntimeError(f"{method} seed {seed} did not start from the checkpoint")
            if rng_result.spikes != rng_result.curve_spikes[-1]:
                raise RuntimeError(f"{method} seed {seed} returned a point that is not the curve endpoint")
            payload = result_to_dict(
                rng_result, val_eval, test_eval, checkpoint["n_val"], checkpoint["n_test"], elapsed, checkpoint
            )
            payload["method"] = method
            payload["dataset"] = dataset
            payload["seed"] = seed
            payload["hidden"] = HIDDEN
            out.parent.mkdir(parents=True, exist_ok=True)
            temporary = out.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload))
            temporary.replace(out)
            print(
                f"{dataset} {method} seed {seed:02d} "
                f"spikes/sample {payload['spikes_per_sample']:.2f} "
                f"acc {payload['accuracy']:.4f} test_acc {payload['test_accuracy']:.4f}",
                flush=True,
            )


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_section4.py prepare|train|search|all [nmnist|dvs] [methods...]")
    command = sys.argv[1]
    rest = sys.argv[2:]
    datasets = [arg for arg in rest if arg in ("nmnist", "dvs")] or ["nmnist", "dvs"]
    methods = [arg for arg in rest if arg not in ("nmnist", "dvs")]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"Unknown method {m}")
    for dataset in datasets:
        if command in ("prepare", "all"):
            prepare(dataset)
        if command in ("train", "all"):
            train(dataset)
        if command in ("search", "all"):
            search(dataset, methods=methods or None)


if __name__ == "__main__":
    main()
