import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from budgets import budget, training_counts
from config import (
    ADAPTERS,
    METHODS,
    N_CLASSES,
    OPTIMIZERS,
    TASKS,
    candidates,
    configuration,
)
from evaluate import evaluate, predict_global, predict_oracle, score_stage, summarize
from router import PrototypeRouter
from validation import select_on_training_rows, training_folds


class ProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(73)

    def test_settings(self):
        json.dumps(configuration(), allow_nan=False)
        for method in METHODS.values():
            self.assertIn(method["adapter"], ADAPTERS)
            self.assertIn(method["optimizer"], OPTIMIZERS)
        self.assertEqual([len(candidates(s)) for s in range(1, 5)], [6, 12, 12, 12])

    def test_budgets(self):
        counts = self.rng.integers(2, 15, (4, 6))
        for name, method in METHODS.items():
            rows = budget(name, counts)
            self.assertEqual(len(rows), 1 if method["sampling"] == "pooled" else len(TASKS))
            for updates, visits, slots in rows:
                self.assertGreater(updates, 0)
                self.assertGreaterEqual(visits, 0)
                self.assertTrue(0 <= slots <= method["capacity"])
        with self.assertRaises(ValueError):
            budget("PCR", counts[:-1])

    def test_herbcl_adapter_budget(self):
        counts = self.rng.integers(1, 23, (4, 6))
        rows = budget("HerbCL", counts)
        cfg = configuration()
        for row, sizes in zip(rows, counts):
            batches = (int(sum(sizes)) + cfg["batch_size"] - 1) // cfg["batch_size"]
            self.assertEqual(row, (cfg["epochs"] * batches, 0, 0))
        self.assertEqual(rows, budget("Vanilla LoRA", counts))
        self.assertNotIn("HerbCL", cfg["controlled_comparison"]["baselines"])

    def test_candidates(self):
        x = np.zeros((1, N_CLASSES))
        x[0, 2] = 1
        x[0, -1] = 2
        self.assertEqual(predict_global(x, 1).item(), 2)
        self.assertEqual(predict_global(x, 2).item(), N_CLASSES - 1)
        self.assertEqual(predict_oracle(x, 2, [1]).item(), 2)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            predict_global(x, 1)

    def test_router(self):
        router = PrototypeRouter()
        train = self.rng.normal(size=(16, 7))
        router.fit_next(train)
        bank = router.banks[0].copy()
        router.fit_next(self.rng.normal(size=train.shape))
        np.testing.assert_array_equal(bank, router.banks[0])
        x = self.rng.normal(size=(9, 2, 7))
        z = self.rng.normal(size=(9, 2, N_CLASSES))
        order = self.rng.permutation(len(x))
        np.testing.assert_array_equal(
            router.predict(x[order], z[order]), router.predict(x, z)[order]
        )
        with self.assertRaises(ValueError):
            router.route(x[:, :1])

    def test_routing_uses_selected_branch(self):
        router = PrototypeRouter(centers=1, starts=1)
        router.fit_next([[1, 0]])
        router.fit_next([[0, 1]])
        x = np.array([[[1, 0], [1, 0]], [[0, 1], [0, 1]]])
        z = np.zeros((2, 2, N_CLASSES))
        z[:, 0, -1], z[:, 1, 0] = 1, 1
        np.testing.assert_array_equal(router.route(x), [1, 2])
        np.testing.assert_array_equal(router.predict(x, z), [N_CLASSES - 1, 0])

    def test_retention(self):
        rows = self.rng.uniform(0, 100, (4, 4))
        scores = summarize([row[: j + 1] for j, row in enumerate(rows)])
        self.assertAlmostEqual(scores["AA"], np.mean(rows[-1]))
        self.assertAlmostEqual(scores["BWT"], np.mean(rows[-1, :3] - rows.diagonal()[:3]))
        peak = np.array([max(rows[j:3, j]) for j in range(3)])
        self.assertAlmostEqual(scores["FM"], np.mean(peak - rows[-1, :3]))
        with self.assertRaises(ValueError):
            score_stage([0], [6], [1], 1)

    def test_score_files(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            labels = np.concatenate([self.rng.choice(ids, size=3) for _, ids in TASKS])
            for stage in range(1, len(TASKS) + 1):
                t = np.repeat(np.arange(1, stage + 1), 3)
                y = labels[: len(t)]
                z = self.rng.normal(size=(len(t), N_CLASSES))
                p = Path(folder) / f"stage{stage}.npz"
                np.savez(p, id=np.arange(len(y)), y=y, task=t, logits=z)
                paths.append(p)
            self.assertFalse(evaluate(paths)["task_known"])
            self.assertTrue(evaluate(paths, oracle=True)["task_known"])
            self.assertIsNone(evaluate(paths[-1:], joint=True)["FM"])
            np.savez(p, id=np.arange(len(y)) + 1, y=y, task=t, logits=z)
            with self.assertRaises(ValueError):
                evaluate(paths)

    def test_train_only_stratification(self):
        tasks = np.repeat([1, 1, 3, 3], 7)
        labels = np.repeat([0, 1, 0, 1], 7)
        split = np.where(np.arange(len(tasks)) % 7 == 0, "test", "train")
        held = []
        for fit, valid in training_folds(tasks, labels, split):
            self.assertFalse(set(fit) & set(valid))
            self.assertTrue(np.all(split[np.r_[fit, valid]] == "train"))
            self.assertEqual(len(set(zip(tasks[valid], labels[valid]))), 4)
            held.extend(valid)
        self.assertEqual(sorted(held), np.flatnonzero(split == "train").tolist())

    def test_selection_ignores_test_rows(self):
        values = self.rng.normal(size=16)
        split = np.array(["train"] * 15 + ["test"])

        def score(option, fit, valid):
            self.assertNotIn(15, fit)
            self.assertNotIn(15, valid)
            center = np.mean(values[fit]) + option
            return -np.mean((values[valid] - center) ** 2)

        def choose():
            return select_on_training_rows((-1, 0, 1), score, [1] * 16, [0] * 16, split)

        before = choose()
        values[-1] = np.nan
        self.assertEqual(choose(), before)

    def test_six_and_twelve_columns(self):
        x = self.rng.normal(size=(7, N_CLASSES))
        for fn, args in [(predict_global, ()), (predict_oracle, ([1] * len(x),))]:
            np.testing.assert_array_equal(fn(x, 1, *args), fn(x[:, :6], 1, *args))
            with self.assertRaises(ValueError):
                fn(x[:, :6], 2, *args)

    def test_score_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "terminal.npz"
            t = np.arange(1, len(TASKS) + 1)
            y = np.array([ids[0] for _, ids in TASKS])
            z = self.rng.normal(size=(len(t), N_CLASSES))
            np.savez(path, sample_id=t, y=y, task=t, global_logits=z)
            first = evaluate([path], joint=True)
            np.savez(path, ids=t, y=y, t=t, logits=z)
            self.assertEqual(first, evaluate([path], joint=True))
            np.savez(path, id=t, sample_id=t + 1, task=t, y=y, global_logits=z)
            with self.assertRaises(ValueError):
                evaluate([path], joint=True)

    def test_prototype_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            train, test = [], []
            for stage in range(1, len(TASKS) + 1):
                train.append(Path(folder) / f"fit{stage}.npz")
                test.append(Path(folder) / f"test{stage}.npz")
                np.savez(
                    train[-1],
                    id=np.arange(10) + stage * 10,
                    task=np.full(10, stage),
                    embeddings=self.rng.normal(size=(10, 5)),
                )
                tasks = np.arange(1, stage + 1)
                labels = np.array([ids[0] for _, ids in TASKS[:stage]])
                width = len(candidates(stage))
                np.savez(
                    test[-1],
                    sample_id=tasks,
                    task=tasks,
                    y=labels,
                    embeddings=self.rng.normal(size=(stage, stage, 5)),
                    branch_logits=self.rng.normal(size=(stage, stage, width)),
                )
            report = evaluate(test, prototype_train=train)
            self.assertEqual(report["mode"], "prototype_control")
            self.assertFalse(report["task_known"])
            with self.assertRaises(ValueError):
                evaluate(test, oracle=True, prototype_train=train)
            np.savez(
                train[0],
                id=np.arange(10),
                task=np.ones(10, int),
                embeddings=self.rng.normal(size=(10, 5)),
            )
            with self.assertRaisesRegex(ValueError, "both training and evaluation"):
                evaluate(test, prototype_train=train)

    def test_budget_manifest_excludes_test(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.csv"
            rows = ["split,task_id,class_id"]
            for t, (_, labels) in enumerate(TASKS, 1):
                rows.extend(f"train,{t},{y}" for y in labels)
            path.write_text("\n".join(rows), encoding="utf8")
            first = training_counts(path)
            path.write_text("\n".join(rows + ["test,1,0"]), encoding="utf8")
            self.assertEqual(first, training_counts(path))
            self.assertEqual(sum(map(sum, first)), len(rows) - 1)


if __name__ == "__main__":
    unittest.main()
