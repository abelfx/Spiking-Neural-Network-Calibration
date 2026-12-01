"""Train the frozen checkpoint and run the Section 3 searches."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from afdc import AFDCConfig, decode, run_afdc, run_constrained_pso, run_local_gaussian, run_random_search
from lif import adam_train, init_weights, predict_chunk, run_from_current

HIDDEN = 40
TRAIN_SEED = 2026
LR = 2e-3
BATCH = 256
MAX_EPOCHS = 12
# Class-stratified 90% of the 60,000 N-MNIST training files at seed 2026.
# Twelve epochs at batch 256 is 2,532 Adam updates. DVS128 uses the same
# update count, because its fit split is about 1,000 recordings and the same
# epoch count would be only a few dozen updates.
NMNIST_FIT_SAMPLES = 54001
BETA0 = 0.8
THETA0 = 1.0
N_RUNS = 30


def epochs_for(name: str, n_fit: int) -> int:
    if name != "dvs":
        return MAX_EPOCHS
    per_epoch = (n_fit + BATCH - 1) // BATCH
    nmnist_per_epoch = (NMNIST_FIT_SAMPLES + BATCH - 1) // BATCH
    target = MAX_EPOCHS * nmnist_per_epoch
    return max(MAX_EPOCHS, (target + per_epoch - 1) // per_epoch)


def load_split(processed: Path, name: str):
    frames = np.load(processed / f"{name}_train_frames.npy", mmap_mode="r")
    labels = np.load(processed / f"{name}_train_labels.npy")
    train_idx = np.load(processed / f"{name}_train_idx.npy")
    val_idx = np.load(processed / f"{name}_val_idx.npy")
    test_frames = np.load(processed / f"{name}_test_frames.npy", mmap_mode="r")
    test_labels = np.load(processed / f"{name}_test_labels.npy")
    meta = json.loads((processed / f"{name}_meta.json").read_text())
    return frames, labels, train_idx, val_idx, test_frames, test_labels, meta


def _batches(frames, idx, batch):
    """Yield float32 batches without holding the whole split in memory."""
    for start in range(0, len(idx), batch):
        chosen = idx[start : start + batch]
        yield frames[chosen].astype(np.float32, copy=False)


def evaluate_split(frames, labels, weights, idx=None, batch=512):
    if idx is None:
        idx = np.arange(len(labels))
    correct = 0
    spikes = 0
    sop = 0
    for start in range(0, len(idx), batch):
        chosen = idx[start : start + batch]
        xb = frames[chosen].astype(np.float32, copy=False)
        yb = labels[chosen]
        sp, pred, op, _ = predict_chunk(xb, weights)
        correct += int((pred == yb).sum())
        spikes += int(sp)
        sop += int(op)
    return spikes, correct, sop, int(len(idx))


def train_checkpoint(processed: Path, name: str, out_path: Path):
    frames, labels, train_idx, val_idx, _, _, meta = load_split(processed, name)
    din = int(meta["din"])
    classes = int(meta["classes"])
    rng = np.random.default_rng(TRAIN_SEED)
    weights = init_weights(din, HIDDEN, classes, rng, beta=BETA0, theta=THETA0)
    epochs = epochs_for(name, len(train_idx))
    # Train on the fit split only. The validation split is not used to stop training.
    weights, history = adam_train(
        frames, labels, weights, steps=epochs, lr=LR, rng=rng, batch_size=BATCH, index=train_idx
    )
    train_s, train_c, train_e, n_fit = evaluate_split(frames, labels, weights, train_idx)
    val_s, val_c, val_e, n_val = evaluate_split(frames, labels, weights, val_idx)
    w1, b1, beta1, theta1, w2, b2, beta2, theta2 = weights
    np.savez(
        out_path,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        beta1=np.float32(beta1),
        theta1=np.float32(theta1),
        beta2=np.float32(beta2),
        theta2=np.float32(theta2),
        train_loss=np.array(history, dtype=np.float64),
        train_correct=train_c,
        train_spikes=train_s,
        train_sop=train_e,
        n_fit=n_fit,
        val_correct=val_c,
        val_spikes=val_s,
        val_sop=val_e,
        n_val=n_val,
        hidden=HIDDEN,
        epochs=epochs,
        lr=LR,
        batch=BATCH,
        train_seed=TRAIN_SEED,
    )
    return {
        "train_loss": history,
        "train_accuracy": train_c / n_fit,
        "val_accuracy": val_c / n_val,
        "val_spikes_per_sample": val_s / n_val,
        "epochs": epochs,
    }


def _load_weights(path: Path):
    ckpt = np.load(path)
    weights = (
        ckpt["w1"],
        ckpt["b1"],
        np.float32(ckpt["beta1"]),
        np.float32(ckpt["theta1"]),
        ckpt["w2"],
        ckpt["b2"],
        np.float32(ckpt["beta2"]),
        np.float32(ckpt["theta2"]),
    )
    return weights, ckpt


def build_evaluator(frames, labels, weights, idx, batch=1024, cfg=None):
    """Precompute the first-layer current. Calibration changes only beta and theta."""
    cfg = cfg or AFDCConfig()
    w1, b1, beta1, theta1, w2, b2, beta2, theta2 = weights
    n = len(idx)
    steps = frames.shape[1]
    hidden = w1.shape[1]
    current = np.empty((n, steps, hidden), dtype=np.float32)
    active = np.empty(n, dtype=np.int64)
    ordered_labels = labels[idx]
    for start in range(0, n, batch):
        chosen = idx[start : start + batch]
        xb = frames[chosen].astype(np.float32, copy=False)
        current[start : start + len(chosen)] = xb @ w1 + b1
        active[start : start + len(chosen)] = np.count_nonzero(xb > 0.0, axis=(1, 2))
    theta0 = np.array([float(theta1), float(theta2)], dtype=np.float64)
    beta0 = np.array([float(beta1), float(beta2)], dtype=np.float64)

    def evaluate(z):
        theta, beta = decode(z, theta0, beta0, cfg)
        spikes, pred, sop, _ = run_from_current(
            current, w2, b2, np.float32(beta[0]), np.float32(theta[0]), np.float32(beta[1]), np.float32(theta[1]), active
        )
        correct = int((pred == ordered_labels).sum())
        return int(spikes), correct, int(sop)

    def layer_stats(z):
        theta, beta = decode(z, theta0, beta0, cfg)
        spikes, pred, sop, out_counts = run_from_current(
            current, w2, b2, np.float32(beta[0]), np.float32(theta[0]), np.float32(beta[1]), np.float32(theta[1]), active
        )
        out_sp = int(out_counts.sum())
        hid_sp = int(spikes - out_sp)
        int_sop = int(hid_sp * w2.shape[1])
        correct = int((pred == ordered_labels).sum())
        return hid_sp, out_sp, correct, int_sop, int(sop)

    evaluate.layer_stats = layer_stats
    evaluate.n_examples = n
    evaluate.dim = 4
    evaluate.theta0 = theta0
    evaluate.beta0 = beta0
    evaluate.cfg = cfg
    return evaluate


def run_one(method, evaluate, seed, cfg):
    rng = np.random.default_rng(seed)
    if method == "afdc":
        return run_afdc(evaluate, evaluate.theta0, evaluate.beta0, rng, cfg)
    if method == "pso":
        return run_constrained_pso(evaluate, rng, cfg)
    if method == "theta_only":
        return run_afdc(evaluate, evaluate.theta0, evaluate.beta0, rng, cfg, tune_beta=False)
    if method == "beta_only":
        return run_afdc(evaluate, evaluate.theta0, evaluate.beta0, rng, cfg, tune_theta=False)
    if method == "no_decay":
        return run_afdc(evaluate, evaluate.theta0, evaluate.beta0, rng, cfg, decay=False)
    if method == "no_repair":
        return run_afdc(evaluate, evaluate.theta0, evaluate.beta0, rng, cfg, anchor_repair=False)
    if method == "scalar_cross":
        return run_afdc(evaluate, evaluate.theta0, evaluate.beta0, rng, cfg, paired_crossover=False)
    if method == "random":
        return run_random_search(evaluate, rng, cfg)
    if method == "local":
        return run_local_gaussian(evaluate, rng, cfg)
    raise KeyError(method)


def result_to_dict(result, evaluate, test_eval, n_val, n_test, seconds, checkpoint, cfg=None):
    cfg = cfg or getattr(evaluate, "cfg", AFDCConfig())
    theta, beta = decode(result.z, evaluate.theta0, evaluate.beta0, cfg)
    test_spikes, test_correct, test_sop = test_eval(result.z)
    floor = int(checkpoint["floor_correct"])
    out = {
        "spikes": result.spikes,
        "correct": result.correct,
        "sop": result.sop,
        "spikes_per_sample": result.spikes / n_val,
        "accuracy": result.correct / n_val,
        "sop_per_sample": result.sop / n_val,
        "test_spikes": test_spikes,
        "test_correct": test_correct,
        "test_sop": test_sop,
        "test_spikes_per_sample": test_spikes / n_test,
        "test_accuracy": test_correct / n_test,
        "test_sop_per_sample": test_sop / n_test,
        "curve_spikes": [int(s) for s in result.curve_spikes],
        "curve_correct": [int(c) for c in result.curve_correct],
        "n_evals": result.n_evals,
        "theta": [float(v) for v in theta],
        "beta": [float(v) for v in beta],
        "seconds": seconds,
        "floor_correct": floor,
        "floor_held": bool(result.correct >= floor),
        "ckpt_spikes": int(checkpoint["spikes"]),
        "ckpt_correct": int(checkpoint["correct"]),
        "ckpt_sop": int(checkpoint["sop"]),
        "ckpt_test_spikes": int(checkpoint["test_spikes"]),
        "ckpt_test_correct": int(checkpoint["test_correct"]),
        "ckpt_test_sop": int(checkpoint["test_sop"]),
        "n_val": n_val,
        "n_test": n_test,
    }
    if hasattr(evaluate, "layer_stats") and hasattr(test_eval, "layer_stats"):
        z0 = np.full(evaluate.dim, 0.5, dtype=np.float64)
        h, o, _, i_sop, _ = evaluate.layer_stats(result.z)
        th, to, _, ti_sop, _ = test_eval.layer_stats(result.z)
        ch, co, _, ci_sop, _ = evaluate.layer_stats(z0)
        tch, tco, _, tci_sop, _ = test_eval.layer_stats(z0)
        out.update(
            {
                "hidden_spikes": h,
                "output_spikes": o,
                "internal_sop": i_sop,
                "test_hidden_spikes": th,
                "test_output_spikes": to,
                "test_internal_sop": ti_sop,
                "ckpt_hidden_spikes": ch,
                "ckpt_output_spikes": co,
                "ckpt_internal_sop": ci_sop,
                "ckpt_test_hidden_spikes": tch,
                "ckpt_test_output_spikes": tco,
                "ckpt_test_internal_sop": tci_sop,
            }
        )
    return out


METHODS = (
    "afdc",
    "pso",
    "random",
    "local",
    "theta_only",
    "beta_only",
    "no_decay",
    "no_repair",
    "scalar_cross",
)
