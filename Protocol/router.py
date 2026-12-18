from numbers import Integral

import numpy as np

from config import N_CLASSES, PROTOTYPE, candidates


def matrix(values, width=None):
    x = np.asarray(values)
    if x.dtype.kind not in "iuf" or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite score or feature matrix")
    if width is not None and x.shape[1] != width:
        raise ValueError("Unexpected feature dimension")
    return x.astype(float, copy=False)


def seen_scores(logits, stage):
    ids = np.array(candidates(stage))
    x = matrix(logits)
    if x.shape[1] == N_CLASSES:
        return ids, x[:, ids]
    if x.shape[1] == len(ids):
        return ids, x
    raise ValueError("Supply scores in global or sorted seen-class order")


def predict_global(logits, stage):
    ids, x = seen_scores(logits, stage)
    return ids[x.argmax(axis=1)]


def normalize(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("Expected nonzero descriptors of finite norm")
    return x / lengths


class PrototypeRouter:
    def __init__(
        self, centers=PROTOTYPE["centers"], starts=PROTOTYPE["starts"], seed=PROTOTYPE["seed"]
    ):
        if any(not isinstance(v, Integral) or v < 1 for v in (centers, starts)):
            raise ValueError("Positive center and restart counts required")
        self.centers, self.starts, self.seed = centers, starts, seed
        self.banks = []

    def fit_next(self, train_embeddings):
        candidates(len(self.banks) + 1)
        width = self.banks[0].shape[1] if self.banks else None
        x = normalize(matrix(train_embeddings, width))
        if len(x) < self.centers:
            raise ValueError("Too few training examples for the requested centers")
        rng = np.random.default_rng(self.seed)
        best_score, best = -np.inf, None
        for _ in range(self.starts):
            centers = x[rng.choice(len(x), self.centers, replace=False)]
            for _ in range(100):
                assignment = (x @ centers.T).argmax(axis=1)
                sums = np.zeros_like(centers)
                np.add.at(sums, assignment, x)
                valid = np.linalg.norm(sums, axis=1) > 1e-12
                updated = centers.copy()
                updated[valid] = normalize(sums[valid])
                change = np.max(np.abs(updated - centers))
                centers = updated
                if change < 1e-7:
                    break
            quality = (x @ centers.T).max(axis=1).sum()
            if quality > best_score:
                best_score, best = quality, centers
        self.banks.append(best)

    def route(self, embeddings):
        x = np.asarray(embeddings, dtype=float)
        if (
            not self.banks
            or x.ndim != 3
            or x.shape[1:] != (len(self.banks), self.banks[0].shape[1])
        ):
            raise ValueError("Supply embeddings from all and only the fitted branches")
        scores = [
            np.max(normalize(matrix(x[:, j])) @ bank.T, axis=1)
            for j, bank in enumerate(self.banks)
        ]
        return np.column_stack(scores).argmax(axis=1) + 1

    def predict(self, embeddings, branch_logits):
        route = self.route(embeddings)
        z = np.asarray(branch_logits)
        if (
            z.ndim != 3
            or z.shape[:2] != (len(route), len(self.banks))
            or z.dtype.kind not in "iuf"
            or not np.isfinite(z).all()
        ):
            raise ValueError("Expected finite scores for every seen branch")
        selected = z[np.arange(len(route)), route - 1]
        return predict_global(selected, len(self.banks))
