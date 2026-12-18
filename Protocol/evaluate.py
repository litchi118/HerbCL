import argparse
import json

import numpy as np

from config import TASKS, candidates
from router import PrototypeRouter, predict_global, seen_scores


def read_field(data, *aliases):
    names = [name for name in aliases if name in data.files]
    if not names:
        raise ValueError("Missing field. Expected one of " + ", ".join(aliases))
    value = data[names[0]]
    if any(not np.array_equal(data[k], value) for k in names[1:]):
        raise ValueError("Conflicting fields " + ", ".join(names))
    return value


def sample_ids(data):
    ids = read_field(data, "sample_id", "id", "ids")
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iuU":
        raise ValueError("Supply a vector of sample IDs")
    keys = [str(item).strip() for item in ids.tolist()]
    if "" in keys or len(set(keys)) != len(keys):
        raise ValueError("Expected unique nonempty sample IDs")
    return keys


def task_vector(tasks, n, stage):
    candidates(stage)
    t = np.asarray(tasks)
    if t.shape != (n,) or t.dtype.kind not in "iu" or t.min() < 1 or t.max() > stage:
        raise ValueError("Expected one seen task number per item")
    return t


def predict_oracle(logits, stage, true_tasks):
    ids, x = seen_scores(logits, stage)
    t = task_vector(true_tasks, len(x), stage)
    groups = np.asarray([labels for _, labels in TASKS])[t - 1]
    columns = np.searchsorted(ids, groups)
    local = np.take_along_axis(x, columns, axis=1).argmax(axis=1)
    return groups[np.arange(len(x)), local]


def score_stage(predictions, targets, tasks, stage):
    y, pred = np.asarray(targets), np.asarray(predictions)
    if (
        y.ndim != 1
        or not y.size
        or pred.shape != y.shape
        or y.dtype.kind not in "iu"
        or pred.dtype.kind not in "iu"
    ):
        raise ValueError("Expected paired integer labels and decisions")
    t = task_vector(tasks, len(y), stage)
    if not np.isin(pred, candidates(stage)).all():
        raise ValueError("Unknown prediction")
    row = []
    for j, (_, ids) in enumerate(TASKS[:stage], 1):
        mask = t == j
        if not mask.any() or not np.isin(y[mask], ids).all():
            raise ValueError("Missing task or inconsistent target")
        row.append(100.0 * np.mean(y[mask] == pred[mask]))
    return np.array(row)


def summarize(rows):
    m = [np.asarray(row, dtype=float) for row in rows]
    if not 1 <= len(m) <= len(TASKS) or any(
        row.shape != (s,) or not np.isfinite(row).all() or np.any((row < 0) | (row > 100))
        for s, row in enumerate(m, 1)
    ):
        raise ValueError("Expected a lower triangular accuracy history")
    aa = float(m[-1].mean())
    if len(m) == 1:
        return {"AA": aa, "FM": None, "BWT": None}
    final = m[-1][:-1]
    first = np.array([row[i] for i, row in enumerate(m[:-1])])
    peak = np.array([max(row[i] for row in m[i:-1]) for i in range(len(final))])
    return {"AA": aa, "FM": float(np.mean(peak - final)), "BWT": float(np.mean(final - first))}


def fit_current_task(router, path, stage, training_ids):
    with np.load(path, allow_pickle=False) as data:
        ids = sample_ids(data)
        t = task_vector(read_field(data, "task", "t"), len(ids), stage)
        x = read_field(data, "embeddings")
        if np.any(t != stage) or x.ndim != 2 or x.shape[0] != len(ids):
            raise ValueError("Expected only current-task training embeddings")
        if training_ids.intersection(ids):
            raise ValueError("A training ID recurs across tasks")
        router.fit_next(x)
        training_ids.update(ids)


def evaluate(files, *, oracle=False, joint=False, prototype_train=None):
    stages = [len(TASKS)] if joint else list(range(1, len(TASKS) + 1))
    if len(files) != len(stages):
        raise ValueError("Supply one terminal file for joint evaluation or one file per stage")
    router = None
    if prototype_train is not None:
        if oracle or joint or len(prototype_train) != len(stages):
            raise ValueError(
                "Use the prototype control with one training file per sequential task"
            )
        router = PrototypeRouter()
    training_ids = set()
    previous, rows = {}, []
    for stage, path in zip(stages, files):
        if router is not None:
            fit_current_task(router, prototype_train[stage - 1], stage, training_ids)
        with np.load(path, allow_pickle=False) as data:
            ids = sample_ids(data)
            if training_ids.intersection(ids):
                raise ValueError("A sample ID appears in both training and evaluation")
            y = read_field(data, "y")
            t = read_field(data, "task", "t")
            if y.shape != (len(ids),) or t.shape != y.shape:
                raise ValueError("Sample, task and label counts differ")
            if router is not None:
                x = read_field(data, "embeddings")
                branches = read_field(data, "branch_logits", "logits")
                pred = router.predict(x, branches)
            else:
                scores = read_field(data, "global_logits", "logits")
                pred = (
                    predict_oracle(scores, stage, t)
                    if oracle
                    else predict_global(scores, stage)
                )
        row = score_stage(pred, y, t, stage)
        members = dict(zip(ids, zip(y.tolist(), t.tolist())))
        old = {key: pair for key, pair in members.items() if pair[1] < stage}
        if not joint and old != previous:
            raise ValueError("Earlier test membership, targets or tasks changed")
        previous = members
        rows.append(row)
    metrics = (
        {"AA": float(rows[-1].mean()), "FM": None, "BWT": None} if joint else summarize(rows)
    )
    return {
        "mode": "prototype_control" if router else ("oracle" if oracle else "global"),
        "task_known": oracle,
        "joint": joint,
        "per_task": [r.tolist() for r in rows],
        **metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate external class scores or a hard prototype control.",
        epilog=(
            "Use consistent unique IDs across files. Global scores have one column per seen class "
            "or all 12 classes. For the prototype control provide test embeddings [N,S,D] "
            "and branch_logits [N,S,C] in task order, where S is the stage."
        ),
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Stage NPZs with sample_id/id/ids, y, task/t and global_logits/logits for score evaluation",
    )
    parser.add_argument(
        "--oracle", action="store_true", help="Restrict predictions to the known task's classes"
    )
    parser.add_argument("--joint", action="store_true", help="Score one terminal file")
    parser.add_argument(
        "--prototype-train",
        nargs=len(TASKS),
        metavar="TRAIN",
        help="Current-task NPZs in order with IDs, task/t and embeddings [N,D]",
    )
    args = parser.parse_args()
    try:
        report = evaluate(
            args.files,
            oracle=args.oracle,
            joint=args.joint,
            prototype_train=args.prototype_train,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
