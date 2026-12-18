from numbers import Integral

import numpy as np

from config import FOLD_SEED, FOLDS, TASKS


def training_folds(task_ids, class_ids, partitions, folds=FOLDS, seed=FOLD_SEED):
    tasks, labels, split = map(np.asarray, (task_ids, class_ids, partitions))
    if tasks.ndim != 1 or labels.shape != tasks.shape or split.shape != tasks.shape:
        raise ValueError("Expected one task, class and partition per row")
    if tasks.dtype.kind not in "iu" or labels.dtype.kind not in "iu":
        raise ValueError("Use integer task and class IDs")
    if not np.isin(split, ("train", "test")).all():
        raise ValueError("Expected train or test")
    if not isinstance(folds, Integral) or folds < 2:
        raise ValueError("At least two folds are required")
    train = np.flatnonzero(split == "train")
    if not len(train):
        raise ValueError("Training rows are required")
    strata = {}
    for i in train:
        task, label = int(tasks[i]), int(labels[i])
        if not 1 <= task <= len(TASKS) or label not in TASKS[task - 1][1]:
            raise ValueError("Training class outside its task")
        strata.setdefault((task, label), []).append(i)
    rng = np.random.default_rng(seed)
    assignment = np.full(len(split), -1, dtype=int)
    for key in sorted(strata):
        rows = rng.permutation(strata[key])
        if len(rows) < folds:
            raise ValueError("Each training task/class stratum must cover every fold")
        assignment[rows] = np.arange(len(rows)) % folds
    for fold in range(folds):
        held = assignment[train] == fold
        yield train[~held], train[held]


def select_on_training_rows(options, fit_and_score, task_ids, class_ids, partitions):
    splits = list(training_folds(task_ids, class_ids, partitions))
    best, highest = None, -np.inf
    for option in options:
        scores = [
            float(fit_and_score(option, fit.copy(), valid.copy())) for fit, valid in splits
        ]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite fold score")
        mean = np.mean(scores)
        if mean > highest:
            best, highest = option, mean
    if highest == -np.inf:
        raise ValueError("Supply at least one option")
    return best
