# HerbCL Evaluation Protocol

This directory provides the comparison configurations, training-budget calculator, offline score evaluator, hard prototype routing control, and image-level training fold utilities for the controlled herbal comparison. The prototype control selects a single branch, whereas the extended model uses a separate decision rule. Training implementations, checkpoints, embeddings, and per-image score files are outside the scope of this directory.

## Quick checks

Use Python 3.10 or later with NumPy 2.0 or later. Run the commands from inside `protocol/`. The unit tests use synthetic inputs and require no external benchmark files.

```bash
python -m unittest test_protocol.py
python config.py
python config.py --method PCR --seed 42
```

`config.py` defines the class mapping, task order, seeds, preprocessing, optimizer settings, and method-specific adaptations. The six controlled baselines are listed separately from the archived EWC and LwF settings. The HerbCL budget covers gradient updates during adapter training. The 0.70 threshold applies only to the historical batch control and is inactive in the per-image evaluator.

## Training budgets

Use the split manifest (`dataset_index.csv`) at the repository root. The calculator reads `split` (train or test), `task_id` (1 through 4), and `class_id` (0 through 11), using rows marked train. Each task requires at least one training image from each of its six classes.

```bash
python budgets.py ../dataset_index.csv
python budgets.py ../dataset_index.csv --method "DRC (MAFDRC)"
```

Each output row reports optimizer updates, replay visits, and occupied exemplar slots for one stage, derived deterministically from the split manifest and configured sampling rules. Shared Joint runs once on the pooled data. A replay visit counts each draw from memory, including repeated draws.

## Offline evaluation

The commands below require external NPZ inputs. All arrays in a file must share the same row order, using stable, globally unique sample identifiers and NumPy arrays that load without pickle.

| Field | Required format |
| --- | --- |
| `sample_id` (or `id`, `ids`) | One integer or Unicode string per image |
| `task` (or `t`) | One integer task number per image, starting at 1 |
| `y` | One integer global class ID per test image, starting at 0 |

Each sequential test file includes all tasks seen through that stage, and earlier test IDs, labels, and task assignments must remain consistent across stages. At stage S, provide C = 12 scores in global class order or one column per seen class in ascending ID order (six columns at stage 1).

### Global scores, known-task control, and offline joint training

In addition to the three fields above, supply `global_logits` (or `logits`) with shape `[N, C]`, where `N` is the number of rows in the file.

```bash
python evaluate.py stage1.npz stage2.npz stage3.npz stage4.npz
python evaluate.py --oracle stage1.npz stage2.npz stage3.npz stage4.npz
python evaluate.py --joint terminal.npz
```

Global prediction evaluates all seen classes, whereas `--oracle` restricts candidates to the known task. Joint evaluation scores stage 4 only.

### Hard prototype control

```bash
python evaluate.py \
  --prototype-train fit1.npz fit2.npz fit3.npz fit4.npz \
  test1.npz test2.npz test3.npz test4.npz
```

* Each fit file contains `sample_id`, `task`, and `embeddings` of shape `[N, D]` from the current task only, with at least eight rows per task and a consistent embedding dimension `D` across tasks.
* Each test file contains `sample_id`, `task`, `y`, `embeddings` of shape `[N, S, D]`, and `branch_logits` (or `logits`) of shape `[N, S, C]` in task order.
* `router.py` fits a bank of eight centers per task from normalized training embeddings via spherical k-means with ten restarts and seed 42, keeping earlier banks fixed. Each branch is scored by its maximum cosine similarity to its own centers, and the winning branch predicts over all seen labels.
* During sequential fitting and evaluation, the script verifies by sample identifier that training IDs do not repeat across tasks and that test IDs do not overlap with accumulated training IDs.

## Validation and metrics

`validation.py` exposes `training_folds(task_ids, class_ids, partitions)`, which yields fit and validation indices into the original row order using only rows marked train. Using a single random generator seeded at 42, it shuffles images within each task and class stratum and assigns them cyclically to three folds (requiring at least three training rows per stratum). `select_on_training_rows` evaluates candidate options on these folds via a caller-supplied scoring function and selects the option with the highest mean fold score, breaking ties by retaining the first candidate.

`evaluate.py` reports per-task accuracies and their equal-weight final mean (AA) in percent. For each earlier task, signed forgetting (FM) subtracts final accuracy from the highest pre-final accuracy, and backward transfer (BWT) subtracts accuracy at first learning from final accuracy. Both metrics are averaged over earlier tasks in percentage points, and joint evaluation returns null for FM and BWT.
