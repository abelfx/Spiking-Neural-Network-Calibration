"""Checks that the search, the network gradient, and the signed-rank test match Section 3."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afdc import (  # noqa: E402
    AFDCConfig,
    crossover,
    decode,
    dominates,
    floor_correct_count,
    mutate,
    repair,
    run_afdc,
    run_constrained_pso,
    run_local_gaussian,
    run_random_search,
    scale_factor,
)
from data import encode_events, stratified_split  # noqa: E402
from lif import hard_spike, init_weights, loss_and_grads, nll_from_counts, predict_chunk, smooth_spike  # noqa: E402
from statsutil import exact_wilcoxon_p_no_ties, holm, wilcoxon_signed_rank  # noqa: E402


class WalkthroughTest(unittest.TestCase):
    def test_scale_and_mutation_match_section_3(self):
        factor = scale_factor(6, 30, 0.90, 0.40)
        self.assertAlmostEqual(factor, 0.80)
        z2 = np.array([0.80, 0.30])
        z1 = np.array([0.50, 0.50])
        z3 = np.array([0.90, 0.20])
        z4 = np.array([0.20, 0.90])
        mutant = mutate(z2, z1, z3, z4, factor)
        np.testing.assert_allclose(mutant, [1.12, -0.10])
        child = crossover(z2, mutant, np.array([0.97]), forced=0, cr=0.90, paired=True)
        np.testing.assert_allclose(child, mutant)
        repaired = repair(child, z1, 0.50)
        np.testing.assert_allclose(repaired, [0.75, 0.25])

    def test_decode_matches_section_3(self):
        cfg = AFDCConfig()
        theta, beta = decode(np.array([0.75, 0.25]), np.array([1.0]), np.array([0.80]), cfg)
        self.assertAlmostEqual(theta[0], 1.25)
        self.assertAlmostEqual(beta[0], 0.72)
        theta_c, beta_c = decode(np.array([0.50, 0.50]), np.array([1.0]), np.array([0.80]), cfg)
        self.assertAlmostEqual(theta_c[0], 1.0)
        self.assertAlmostEqual(beta_c[0], 0.80)
        parent_t, parent_b = decode(np.array([0.80, 0.30]), np.array([1.0]), np.array([0.80]), cfg)
        self.assertAlmostEqual(parent_t[0], 1.30)
        self.assertAlmostEqual(parent_b[0], 0.736)
        corner_t, corner_b = decode(np.array([1.0, 0.0]), np.array([1.0]), np.array([0.80]), cfg)
        self.assertAlmostEqual(corner_t[0], 1.50)
        self.assertAlmostEqual(corner_b[0], 0.64)

    def test_floor_rejection_and_acceptance(self):
        # Stipulated Section 3.4 outcomes. n is large enough that the accuracies
        # are exactly the stated fractions.
        n = 1000
        correct_ckpt = 900
        floor = floor_correct_count(correct_ckpt, n, 0.01)
        self.assertEqual(floor, 890)
        self.assertFalse(dominates(190, 860, 480, 900, floor))
        self.assertTrue(dominates(310, 900, 480, 900, floor))
        self.assertTrue(dominates(310, 900, 400, 900, floor))
        # An infeasible point never replaces a feasible parent, even with fewer spikes.
        self.assertFalse(dominates(10, 800, 400, 900, floor))
        # Fewer spikes wins inside the floor. A higher spike count does not.
        self.assertTrue(dominates(300, 895, 400, 900, floor))
        self.assertFalse(dominates(450, 899, 400, 900, floor))

    def test_floor_count_on_the_experiment_size(self):
        self.assertEqual(floor_correct_count(5400, 6000, 0.01), 5340)
        self.assertGreaterEqual(5400, floor_correct_count(5400, 6000, 0.01))


class SearchInvariantTest(unittest.TestCase):
    def test_budget_and_feasibility(self):
        cfg = AFDCConfig(n_agents=6, n_generations=3, sigma=0.15)
        calls = {"n": 0}

        def evaluate(z):
            calls["n"] += 1
            # Low first coordinate: few spikes, still accurate.
            # Above 0.8: accuracy collapses.
            correct = 90 if z[0] <= 0.8 else 70
            spikes = int(round(1000 + 800 * z[0]))
            return spikes, correct, 0

        evaluate.n_examples = 100
        evaluate.dim = 2
        result = run_afdc(
            evaluate,
            theta0=np.array([1.0]),
            beta0=np.array([0.8]),
            rng=np.random.default_rng(0),
            cfg=cfg,
        )
        self.assertEqual(result.n_evals, 6 * 4)
        self.assertEqual(calls["n"], 24)
        self.assertEqual(len(result.curve_spikes), 24)
        floor = floor_correct_count(90, 100, cfg.delta)
        self.assertGreaterEqual(result.correct, floor)
        self.assertEqual(result.spikes, result.curve_spikes[-1])

    def test_clip_only_ablation_stays_inside_the_box(self):
        cfg = AFDCConfig(n_agents=5, n_generations=2)

        def evaluate(z):
            self.assertTrue(np.all(z >= -1e-12) and np.all(z <= 1 + 1e-12))
            return int(1000 * z.sum()), 50, 0

        evaluate.n_examples = 50
        evaluate.dim = 4
        run_afdc(
            evaluate,
            theta0=np.ones(2),
            beta0=np.full(2, 0.8),
            rng=np.random.default_rng(1),
            cfg=cfg,
            anchor_repair=False,
        )


class GradientTest(unittest.TestCase):
    def test_smooth_bptt_matches_finite_differences(self):
        rng = np.random.default_rng(2)
        frames = rng.random((4, 3, 3)).astype(np.float32)
        labels = np.array([0, 1, 0, 1])
        weights = init_weights(3, 2, 2, rng, beta=0.7, theta=0.4)
        loss, grads, _ = loss_and_grads(frames, labels, weights, smooth_spike)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-3
        w1 = weights[0]
        numeric = np.zeros_like(w1)
        for index in np.ndindex(w1.shape):
            up = w1.copy()
            down = w1.copy()
            up[index] += eps
            down[index] -= eps
            up_w = (up, *weights[1:])
            down_w = (down, *weights[1:])
            loss_up, _, _ = loss_and_grads(frames, labels, up_w, smooth_spike)
            loss_down, _, _ = loss_and_grads(frames, labels, down_w, smooth_spike)
            numeric[index] = (loss_up - loss_down) / (2 * eps)
        np.testing.assert_allclose(grads[0], numeric, rtol=1e-3, atol=1e-4)

    def test_hard_network_learns_a_separable_pattern(self):
        rng = np.random.default_rng(3)
        n, steps, din = 64, 4, 2
        frames = np.zeros((n, steps, din), dtype=np.float32)
        labels = np.zeros(n, dtype=np.int64)
        labels[n // 2 :] = 1
        frames[: n // 2, :, 0] = 1.0
        frames[n // 2 :, :, 1] = 1.0
        weights = init_weights(din, 6, 2, rng)
        from lif import adam_train

        trained, history = adam_train(frames, labels, weights, steps=12, lr=0.05, rng=rng, batch_size=32)
        self.assertLess(history[-1], history[0])
        from lif import predict_chunk

        _, pred, _, _ = predict_chunk(frames, trained)
        accuracy = (pred == labels).mean()
        self.assertGreater(accuracy, 0.9)

    def test_nll_gradient_is_softmax_minus_label(self):
        counts = np.array([[2.0, 0.0], [0.0, 3.0]])
        labels = np.array([0, 1])
        _, grad = nll_from_counts(counts, labels)
        self.assertEqual(grad.shape, (2, 2))
        self.assertAlmostEqual(grad.sum(), 0.0, places=5)


class StatsTest(unittest.TestCase):
    def test_exact_signed_rank_for_three_differences(self):
        p = exact_wilcoxon_p_no_ties(np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(p, 0.25)

    def test_normal_approximation_detects_a_complete_shift(self):
        x = np.arange(1, 21, dtype=np.float64)
        y = np.zeros(20)
        _, p, n = wilcoxon_signed_rank(x, y)
        self.assertEqual(n, 20)
        self.assertLess(p, 0.001)

    def test_identical_samples_have_p_one(self):
        _, p, n = wilcoxon_signed_rank([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(n, 0)
        self.assertEqual(p, 1.0)

    def test_holm_orders_three_p_values(self):
        adjusted = holm([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


class AccountingTest(unittest.TestCase):
    def test_default_budget_is_620_and_starts_at_the_checkpoint(self):
        cfg = AFDCConfig()
        self.assertEqual(cfg.n_agents * (cfg.n_generations + 1), 620)
        calls = {"n": 0}

        def evaluate(z):
            calls["n"] += 1
            self.assertTrue(np.all(z >= -1e-12) and np.all(z <= 1 + 1e-12))
            spikes = int(round(5000 + 1000 * z.sum()))
            return spikes, 95, int(z.sum() * 10)

        evaluate.n_examples = 100
        evaluate.dim = 4
        theta0 = np.array([1.0, 1.0])
        beta0 = np.array([0.8, 0.8])
        rng = np.random.default_rng(4)
        afdc = run_afdc(evaluate, theta0, beta0, rng, cfg)
        pso = run_constrained_pso(evaluate, np.random.default_rng(4), cfg)
        theta_only = run_afdc(evaluate, theta0, beta0, np.random.default_rng(4), cfg, tune_beta=False)
        beta_only = run_afdc(evaluate, theta0, beta0, np.random.default_rng(4), cfg, tune_theta=False)
        random_result = run_random_search(evaluate, np.random.default_rng(4), cfg)
        local = run_local_gaussian(evaluate, np.random.default_rng(4), cfg)
        self.assertEqual(calls["n"], 620 * 6)
        np.testing.assert_allclose(theta_only.z[1::2], 0.5)
        np.testing.assert_allclose(beta_only.z[0::2], 0.5)
        for result in (afdc, pso, theta_only, beta_only, random_result, local):
            self.assertEqual(result.n_evals, 620)
            self.assertEqual(len(result.curve_spikes), 620)
            self.assertEqual(result.curve_spikes[0], 5000 + 1000 * 2)  # four coordinates at 1/2
            self.assertEqual(result.spikes, result.curve_spikes[-1])
            self.assertGreaterEqual(result.correct, floor_correct_count(95, 100, cfg.delta))

    def test_training_forward_and_evaluation_count_the_same_spikes(self):
        from lif import forward_network

        rng = np.random.default_rng(5)
        frames = rng.integers(0, 2, size=(7, 5, 6)).astype(np.float32)
        weights = init_weights(6, 4, 3, rng, beta=0.8, theta=1.0)
        spikes1, _, spikes2, _ = forward_network(frames, weights, hard_spike)
        spikes, pred, sop, counts = predict_chunk(frames, weights)
        self.assertEqual(spikes, int(spikes1.sum() + spikes2.sum()))
        np.testing.assert_array_equal(pred, counts.argmax(axis=1))
        np.testing.assert_array_equal(counts, spikes2.sum(axis=1).astype(np.int64))
        active = np.count_nonzero(frames > 0.0, axis=(1, 2))
        expected_sop = int(active.sum() * weights[0].shape[1] + spikes1.sum() * weights[4].shape[1])
        self.assertEqual(sop, expected_sop)

    def test_sop_counts_input_fanout_and_hidden_fanout(self):
        frames = np.zeros((1, 1, 1), dtype=np.float32)
        frames[0, 0, 0] = 1.0
        w1 = np.array([[1.0, 1.0]], dtype=np.float32)
        b1 = np.zeros(2, dtype=np.float32)
        w2 = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        b2 = np.zeros(2, dtype=np.float32)
        weights = (w1, b1, np.float32(0.0), np.float32(0.5), w2, b2, np.float32(0.0), np.float32(0.5))
        spikes, pred, sop, counts = predict_chunk(frames, weights)
        self.assertEqual(spikes, 3)
        self.assertEqual(int(pred[0]), 0)
        self.assertEqual(int(counts[0, 0]), 1)
        self.assertEqual(int(counts[0, 1]), 0)
        self.assertEqual(sop, 1 * 2 + 2 * 2)

    def test_encoder_keeps_only_the_declared_window(self):
        x = np.array([0, 1, 33], dtype=np.int16)
        y = np.array([0, 0, 33], dtype=np.int16)
        p = np.array([0, 1, 0], dtype=np.int16)
        t = np.array([0, 100, 300_000], dtype=np.int64)
        frame, kept, valid = encode_events(x, y, p, t, 34, 34, 2, 10, 30_000)
        self.assertEqual(valid, 3)
        self.assertEqual(kept, 2)
        self.assertEqual(frame.shape, (10, 17 * 17 * 2))
        self.assertEqual(int(frame[0, 0]), 1)
        self.assertEqual(int(frame[0, 1]), 1)
        self.assertEqual(int(frame.sum()), 2)

    def test_split_is_stratified_and_disjoint(self):
        labels = np.repeat(np.arange(10), 100)
        train_idx, val_idx = stratified_split(labels, 0.10, 2026)
        self.assertEqual(len(set(train_idx).intersection(val_idx)), 0)
        self.assertEqual(len(train_idx) + len(val_idx), len(labels))
        for label in range(10):
            self.assertEqual(int(np.sum(labels[val_idx] == label)), 10)

    def test_training_does_not_read_the_held_out_rows(self):
        from lif import adam_train

        frames = np.zeros((6, 2, 2), dtype=np.float32)
        frames[:, :, 0] = 1.0
        labels = np.array([0, 0, 0, 1, 1, 1])
        seen = []

        class Recorder:
            def __getitem__(self, idx):
                seen.extend(np.asarray(idx).tolist())
                return frames[idx]

        weights = init_weights(2, 3, 2, np.random.default_rng(0))
        index = np.array([0, 1, 2])
        adam_train(Recorder(), labels, weights, steps=1, lr=0.01, rng=np.random.default_rng(0), batch_size=2, index=index)
        self.assertTrue(set(seen).issubset({0, 1, 2}))
        self.assertGreater(len(seen), 0)


class ReportTest(unittest.TestCase):
    def test_generated_section_uses_only_log_numbers(self):
        import json
        import tempfile
        from pathlib import Path

        from report import audit, build_summary

        cfg_spikes = 10000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            checkpoints = root / "checkpoints"
            results = root / "results"
            processed.mkdir()
            checkpoints.mkdir()
            for dataset, n_val, n_test, n_fit in (("nmnist", 100, 50, 900), ("dvs", 40, 20, 360)):
                meta = {
                    "n_fit": n_fit,
                    "n_bins": 10,
                    "grid": [17, 17] if dataset == "nmnist" else [64, 64],
                    "window_fraction_train": 0.97,
                    "window_fraction_test": 0.95,
                    "n_val": n_val,
                    "n_test": n_test,
                }
                (processed / f"{dataset}_meta.json").write_text(json.dumps(meta))
                np.save(processed / f"{dataset}_train_labels.npy", np.repeat(np.arange(10), n_fit // 10))
                np.save(processed / f"{dataset}_test_labels.npy", np.repeat(np.arange(10), n_test // 10))
                np.savez(
                    checkpoints / f"{dataset}.npz",
                    hidden=np.int64(40),
                    epochs=np.int64(12),
                    lr=np.float64(0.002),
                    batch=np.int64(256),
                    train_seed=np.int64(2026),
                    train_loss=np.array([1.0, 0.5]),
                    train_correct=np.int64(int(0.9 * n_fit)),
                    n_fit=np.int64(n_fit),
                )
                from report import METHODS as REPORT_METHODS

                for method_i, method in enumerate(REPORT_METHODS):
                    for seed in range(30):
                        spikes = cfg_spikes - (len(REPORT_METHODS) - method_i) * 100 - seed
                        correct = n_val - 1
                        folder = results / dataset / method
                        folder.mkdir(parents=True, exist_ok=True)
                        curve = [cfg_spikes] * 620
                        curve[-1] = spikes
                        row = {
                            "spikes": spikes,
                            "correct": correct,
                            "sop": spikes * 3,
                            "test_spikes": cfg_spikes - 50 * (len(REPORT_METHODS) - method_i),
                            "test_correct": n_test - 1,
                            "test_sop": 10,
                            "curve_spikes": curve,
                            "n_evals": 620,
                            "theta": [1.20, 1.15],
                            "beta": [0.75, 0.85],
                            "floor_held": True,
                            "floor_correct": n_val - 2,
                            "ckpt_spikes": cfg_spikes,
                            "ckpt_correct": n_val,
                            "ckpt_sop": cfg_spikes * 3,
                            "ckpt_test_spikes": cfg_spikes,
                            "ckpt_test_correct": n_test,
                            "ckpt_test_sop": 10,
                            "n_val": n_val,
                            "n_test": n_test,
                            "seed": seed,
                            "seconds": 1.0,
                        }
                        (folder / f"seed{seed:02d}.json").write_text(json.dumps(row))
            summary = build_summary(
                processed,
                checkpoints,
                results,
                {"cpu_count": 16, "numpy": "2.5.1", "mem_total_gib": 15.0},
            )
            self.assertLess(summary["datasets"]["nmnist"]["rows"]["afdc"]["spikes_mean"], cfg_spikes / 100)
            tex = root / "section4.tex"
            allowed = build_summary.__module__  # keep import used
            from report import write_tex

            allowed = write_tex(tex, summary)
            found = audit(tex, allowed)
            self.assertIn("30", found)
            broken = tex.read_text().replace("30 seeds", "31 seeds", 1)
            tex.write_text(broken)
            with self.assertRaises(RuntimeError):
                audit(tex, allowed)


if __name__ == "__main__":
    unittest.main()
