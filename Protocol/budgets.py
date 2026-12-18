import argparse
import csv
import json
from collections import Counter
from numbers import Integral

from config import BATCH, EPOCHS, METHODS, TASKS


def training_counts(path):
    counts = Counter()
    with open(path, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"split", "task_id", "class_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Use a CSV with split, task_id and class_id columns")
        for row in reader:
            if row["split"] == "test":
                continue
            if row["split"] != "train":
                raise ValueError("Expected train or test")
            task, label = int(row["task_id"]), int(row["class_id"])
            if not 1 <= task <= len(TASKS) or label not in TASKS[task - 1][1]:
                raise ValueError("Training label outside its task")
            counts[task, label] += 1
    return [
        [counts[task, label] for label in labels] for task, (_, labels) in enumerate(TASKS, 1)
    ]


def budget(method, counts):
    if len(counts) != len(TASKS):
        raise ValueError("Supply one count vector per task")
    for row, (_, labels) in zip(counts, TASKS):
        if len(row) != len(labels) or any(
            not isinstance(n, Integral) or isinstance(n, bool) or n < 1 for n in row
        ):
            raise ValueError("Each local class needs a positive integer count")
    counts = [list(map(int, row)) for row in counts]
    config = METHODS[method]
    policy, capacity = config["sampling"], config["capacity"]

    def batches(n):
        return (n + BATCH - 1) // BATCH

    if policy == "pooled":
        return [(EPOCHS * batches(sum(map(sum, counts))), 0, 0)]
    rows, seen, slots = [], [], 0
    for stage, row in enumerate(counts, 1):
        n = sum(row)
        seen.extend(row)
        updates, visits = EPOCHS * batches(n), 0
        if policy == "reservoir":
            updates = 0
            for _ in range(EPOCHS):
                for start in range(0, n, BATCH):
                    draw = min(slots, config["draw_limit_per_batch"])
                    visits += draw
                    if draw or not config["skip_empty_buffer_update"]:
                        updates += 1
                    slots = min(capacity, slots + min(BATCH, n - start))
        elif policy in ("herding_fusion", "herding_all_epochs"):
            mixed = EPOCHS
            if policy == "herding_fusion":
                mixed = config["fusion_epochs_after_task_1"] if stage > 1 else 0
                if stage > 1 and mixed + config["adapt_epochs_after_task_1"] != EPOCHS:
                    raise ValueError("Invalid phase schedule")
            updates = (EPOCHS - mixed) * batches(n) + mixed * batches(n + slots)
            visits = mixed * slots
            quota = capacity // len(seen)
            slots = sum(min(q, quota) for q in seen)
        elif policy != "current":
            raise ValueError("Unknown sampling policy")
        rows.append((updates, visits, slots))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Derive budgets from a supplied split manifest"
    )
    parser.add_argument("index", help="CSV with split, task_id and class_id")
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    try:
        counts = training_counts(args.index)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    methods = [args.method] if args.method else METHODS
    columns = ("updates", "replay_visits", "occupied_slots")
    report = {m: [dict(zip(columns, row)) for row in budget(m, counts)] for m in methods}
    print(json.dumps(report, indent=2))
