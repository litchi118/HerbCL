import json
from numbers import Integral

CLASS_TO_ID = {
    "baiziren": 0,
    "banxiaqu": 1,
    "chuanxiong": 2,
    "cuwuweizi": 3,
    "danggui": 4,
    "dangshen": 5,
    "fuling": 6,
    "rougui": 7,
    "suanzaoren": 8,
    "zhigancao": 9,
    "zhihuangqi": 10,
    "zhusha": 11,
}
LOW, HIGH = tuple(range(6)), tuple(range(6, 12))
TASKS = (("optical", LOW), ("optical", HIGH), ("WSI", LOW), ("WSI", HIGH))
N_CLASSES = len(CLASS_TO_ID)
SEEDS = (0, 42, 100)
SPLIT_SEED = 42
EPOCHS, BATCH = 30, 32
FOLDS, FOLD_SEED = 3, 42


SETTING_ORIGIN = {
    "rank": "inherited adapter setting",
    "prompt_tokens_per_domain": "inherited domain prompt setting",
    "centers": "inherited prototype control setting",
    "agreement_threshold": "exploratory batch control only",
}

TASK_ADAPTER = {
    "targets": ("mlp.c_fc", "mlp.c_proj"),
    "rank": 16,
    "alpha": 16,
    "scope": "one per task",
    "prompt_tokens_per_domain": 8,
    "classifier": "shared linear head",
    "loss": "cross-entropy over all 12 classes from stage 1",
    "optimizer": "adamw_task",
}
PROTOTYPE = {"centers": 8, "starts": 10, "seed": 42}
BATCH_CONTROL = {"agreement_threshold": 0.70, "scope": "historical batch control only"}

ADAPTERS = {
    "per_task_mlp": TASK_ADAPTER,
    "shared_mlp": {
        "scope": "one shared adapter across all tasks",
        "targets": ["mlp.c_fc", "mlp.c_proj"],
        "blocks": 12,
        "rank": 16,
        "alpha": 16,
        "input_factor_init_std": 0.0625,
        "output_factor_init": "zeros",
    },
    "sd_attention": {
        "scope": "one Q/V adapter per task with earlier directions held fixed",
        "targets": ["attention.query", "attention.value"],
        "blocks": 12,
        "rank": 10,
        "magnitude_initial_value_each_stage": 0.8,
        "learn_all_magnitudes": True,
        "historical_normalization": (
            "divide each older matrix product by the product of the two factor "
            "Frobenius norms with denominator floor 1e-12"
        ),
        "inference": (
            "add the scaled updates to the fixed query and value matrices using "
            "learned stage coefficients"
        ),
    },
}

OPTIMIZERS = {
    "adamw_task": {
        "name": "AdamW",
        "lr": 0.0002,
        "weight_decay": 0.0001,
        "schedule": "cosine",
        "t_max_epochs": 30,
        "reset": "each task",
    },
    "adamw_joint": {
        "name": "AdamW",
        "lr": 0.0002,
        "weight_decay": 0.0001,
        "schedule": "cosine",
        "t_max_epochs": 30,
        "reset": "once at initialization",
    },
    "sgd_sd": {
        "name": "SGD",
        "lr": 0.008,
        "momentum": 0.9,
        "weight_decay": 0,
        "schedule": "constant",
        "reset": "each task",
    },
    "sgd_pcr": {
        "name": "SGD",
        "adapter_lr": 0.0002,
        "proxy_lr": 0.1,
        "momentum": 0,
        "weight_decay": 0,
        "schedule": "constant",
        "reset": "each task",
    },
    "sgd_drc": {
        "name": "SGD",
        "adapter_lr": 0.0002,
        "new_batchnorm_and_head_lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "schedule": "cosine",
        "t_max_epochs": "length of each phase",
        "reset": "each phase",
    },
}

CONTROLLED_BASELINES = (
    "Vanilla LoRA",
    "SD-LoRA",
    "PCR",
    "DRC (MAFDRC)",
    "iCaRL",
    "Shared Joint",
)
ARCHIVED_SETTINGS = ("EWC", "LwF")

METHODS = {
    "HerbCL": {
        "role": "Sequential adapter training budget only",
        "adapter": "per_task_mlp",
        "optimizer": TASK_ADAPTER["optimizer"],
        "head": TASK_ADAPTER["classifier"],
        "objective": TASK_ADAPTER["loss"],
        "sampling": "current",
        "capacity": 0,
    },
    "Vanilla LoRA": {
        "adapter": "shared_mlp",
        "optimizer": "adamw_task",
        "head": "linear, expand from 6 to 12 rows at task 2, copy previous weights and bias",
        "objective": "cross-entropy over all seen materials",
        "readout": "linear logits",
        "sampling": "current",
        "capacity": 0,
    },
    "SD-LoRA": {
        "adapter": "sd_attention",
        "optimizer": "sgd_sd",
        "head": (
            "two linear six-way heads, each reused on the same material group across devices"
        ),
        "objective": (
            "local cross-entropy, update only the current material group's head and "
            "active adapter parameters"
        ),
        "label_offsets": [0, 6, 0, 6],
        "readout": (
            "merged attention, concatenate the available heads once each in material order"
        ),
        "sampling": "current",
        "capacity": 0,
    },
    "PCR": {
        "adapter": "shared_mlp",
        "optimizer": "sgd_pcr",
        "head": "12 bias-free material proxies",
        "objective": (
            "supervised proxy contrast with two identical copies of each "
            "deterministic embedding"
        ),
        "temperature": 0.09,
        "readout": "cosine against seen proxies divided by temperature",
        "sampling": "reservoir",
        "capacity": 400,
        "draw_limit_per_batch": 10,
        "insert": "after sampling, at every encounter including repeated epochs",
        "skip_empty_buffer_update": True,
    },
    "DRC (MAFDRC)": {
        "adapter": "shared_mlp",
        "optimizer": "sgd_drc",
        "head": (
            "old and new 512-D batch normalization paths with a shared linear head "
            "growing from 6 to 12"
        ),
        "objective": (
            "new-path CE on task 1, then current-six adaptation followed by fusion on "
            "current and retained images"
        ),
        "adapt_epochs_after_task_1": 10,
        "fusion_epochs_after_task_1": 20,
        "fusion": (
            {
                "separated_ce_weight": 0.2,
                "adjusted_ce_weight": 0.8,
                "log_prior_exponent": 1.2,
                "old_teacher_weight": 4,
                "current_teacher_weight": 1,
                "distillation_temperature": 2,
            }
        ),
        "readout": "new-path logits on task 1, sum both paths thereafter",
        "sampling": "herding_fusion",
        "capacity": 400,
    },
    "iCaRL": {
        "adapter": "shared_mlp",
        "optimizer": "adamw_task",
        "head": "linear training head growing from 6 to 12",
        "objective": (
            "binary cross-entropy summed across classes and averaged across examples, "
            "with old sigmoid targets only for non-revisited material IDs and the "
            "labeled material set to one"
        ),
        "readout": (
            "cosine against normalized exemplar means pooled by material across both devices"
        ),
        "sampling": "herding_all_epochs",
        "capacity": 400,
    },
    "Shared Joint": {
        "adapter": "shared_mlp",
        "optimizer": "adamw_joint",
        "head": "fixed linear 12-way head",
        "objective": "global 12-class cross-entropy",
        "readout": "linear logits",
        "sampling": "pooled",
        "capacity": 0,
    },
    "EWC": {
        "role": "additional archived setting",
        "adapter": "shared_mlp",
        "optimizer": "adamw_task",
        "head": "linear, expand from 6 to 12 rows at task 2",
        "objective": (
            "seen-class CE plus a diagonal Fisher weighted squared displacement from "
            "the accumulated Fisher-weighted anchor"
        ),
        "penalty_multiplier": 500,
        "fisher_examples": "first four current training examples per material",
        "readout": "linear logits",
        "sampling": "current",
        "capacity": 0,
    },
    "LwF": {
        "role": "additional archived setting",
        "adapter": "shared_mlp",
        "optimizer": "adamw_task",
        "head": "linear, expand from 6 to 12 rows at task 2",
        "objective": (
            "seen-class CE plus forward KL from the previous model to the current "
            "model on all previously seen classes"
        ),
        "temperature": 2,
        "kl_multiplier": 4,
        "readout": "linear logits",
        "sampling": "current",
        "capacity": 0,
    },
}


def method_config(name, seed):
    if seed not in SEEDS:
        raise ValueError("Unknown training seed")
    method = METHODS[name]
    return {
        "name": name,
        "seed": seed,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        **method,
        "adapter_settings": ADAPTERS[method["adapter"]],
        "optimizer_settings": OPTIMIZERS[method["optimizer"]],
    }


def configuration():
    return {
        "scope": "Herbal comparison settings, adapter budgets, external score evaluation and a hard prototype control",
        "class_to_id": CLASS_TO_ID,
        "task_numbering": "one-based",
        "setting_origin": SETTING_ORIGIN,
        "training_folds": {
            "unit": "image",
            "strata": ["task_id", "class_id"],
            "folds": FOLDS,
            "seed": FOLD_SEED,
        },
        "prototype_routing": "per-image maximum cosine similarity, hard branch selection",
        "dependencies": ["Python >= 3.10", "NumPy >= 2.0"],
        "tasks": TASKS,
        "training_seeds": SEEDS,
        "split_seed": SPLIT_SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "drop_last": False,
        "checkpoint": "last epoch",
        "backbone": "CLIP ViT-B/16",
        "preprocessing": {
            "color": "RGB",
            "size": [224, 224],
            "interpolation": "bilinear",
            "crop": False,
            "random_augmentation": False,
            "scale": "uint8 / 255",
            "mean": [0.48145466, 0.45782750, 0.40821073],
            "std": [0.26862954, 0.26130258, 0.27577711],
        },
        "seen_labels": [candidates(stage) for stage in range(1, len(TASKS) + 1)],
        "controlled_comparison": {
            "baselines": CONTROLLED_BASELINES,
            "baseline_prompts": False,
            "baseline_pruning": False,
        },
        "archived_baseline_settings": ARCHIVED_SETTINGS,
        "adapters": ADAPTERS,
        "optimizers": OPTIMIZERS,
        "methods": METHODS,
        "task_adapter": TASK_ADAPTER,
        "prototype_control": PROTOTYPE,
        "batch_control": BATCH_CONTROL,
    }


def candidates(stage):
    if not isinstance(stage, Integral) or not 1 <= stage <= len(TASKS):
        raise ValueError("Invalid stage")
    return sorted(set().union(*(ids for _, ids in TASKS[:stage])))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect herbal comparison settings and training budgets"
    )
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.seed is not None and not args.method:
        parser.error("--seed requires --method")
    result = configuration()
    if args.method:
        seeds = SEEDS if args.seed is None else (args.seed,)
        result = [method_config(args.method, seed) for seed in seeds]
    print(json.dumps(result, indent=2))
