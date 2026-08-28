#!/usr/bin/env python3
"""Strict nested colony-disjoint evaluation of appearance/geometry fusion.

The five predefined colony folds form the outer evaluation. Within each outer
training partition, four cross-fitting splits create meta-training predictions:
one fold is held out for the stacker, one is used only for CNN early stopping,
and the remaining two train both base learners. The untouched outer fold is
predicted by every inner base-model pair; their fusion probabilities are then
averaged. No labels, samples, preprocessing, tuning, or checkpoint selection
from an outer test fold enter its fitted pipeline.
"""

import argparse
import csv
import json
import random
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from torch import nn

import cnn_transfer_efficientnet as cnn
from landmark_svm_nested_cv import ProcrustesTransformer, load_data


RACES = cnn.RACES
P_FIELDS = [f"p_{race}" for race in RACES]


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_values(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=range(len(RACES)),
                average="macro",
                zero_division=0,
            )
        ),
    }


def macro_f1_scorer(estimator, x, y):
    return metric_values(y, estimator.predict(x))["macro_f1"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_validation_fold(meta_fold, available_folds):
    position = available_folds.index(meta_fold)
    return available_folds[(position + 1) % len(available_folds)]


def validate_split(outer, meta, validation, train_folds, fold_colonies):
    roles = {
        "outer_test": set(fold_colonies[outer]),
        "meta_holdout": set(fold_colonies[meta]),
        "base_validation": set(fold_colonies[validation]),
        "base_train": set().union(*(fold_colonies[fold] for fold in train_folds)),
    }
    names = list(roles)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = roles[left] & roles[right]
            if overlap:
                raise RuntimeError(
                    f"Colony leakage between {left} and {right}: {sorted(overlap)[:3]}"
                )


def svm_grid(quick):
    return {
        "pca": ["passthrough"] if quick else ["passthrough", PCA(0.90), PCA(0.95), PCA(0.99)],
        "classifier__C": [1.0] if quick else [0.01, 0.1, 1, 10, 100],
        "classifier__gamma": ["scale"] if quick else ["scale", 0.001, 0.01, 0.1, 1],
        "classifier__class_weight": ["balanced"] if quick else [None, "balanced"],
    }


def fit_landmark_model(x, y, folds, train_folds, quick, n_jobs, seed):
    mask = np.isin(folds, train_folds)
    inner = PredefinedSplit(test_fold=folds[mask])
    estimator = Pipeline(
        [
            ("procrustes", ProcrustesTransformer()),
            ("pca", "passthrough"),
            ("scale", StandardScaler()),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=seed)),
        ]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Note that pos_label.*")
        search = GridSearchCV(
            estimator,
            svm_grid(quick),
            scoring=macro_f1_scorer,
            cv=inner,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        ).fit(x[mask], y[mask])
    return search


def aligned_probabilities(model, x):
    raw = model.predict_proba(x)
    output = np.zeros((len(x), len(RACES)))
    output[:, np.asarray(model.classes_, dtype=int)] = raw
    return output


def train_cnn_pair(
    records,
    train_folds,
    validation_fold,
    meta_fold,
    outer_fold,
    args,
    device,
):
    training = [row for row in records if row["fold"] in train_folds]
    validation = [row for row in records if row["fold"] == validation_fold]
    meta = [row for row in records if row["fold"] == meta_fold]
    outer = [row for row in records if row["fold"] == outer_fold]
    train_transform, eval_transform = cnn.transforms(args.image_size)
    train_loader = cnn.loader(training, train_transform, args.batch_size, args.workers, True)
    valid_loader = cnn.loader(validation, eval_transform, args.batch_size, args.workers, False)
    meta_loader = cnn.loader(meta, eval_transform, args.batch_size, args.workers, False)
    outer_loader = cnn.loader(outer, eval_transform, args.batch_size, args.workers, False)

    model = cnn.build_model(pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=cnn.class_weights(training, device), label_smoothing=0.05
    )
    cnn.set_trainable(model, "head")
    head_score = cnn.train_phase(
        model,
        train_loader,
        valid_loader,
        device,
        criterion,
        args.head_epochs,
        args.head_lr,
        args.patience,
        args.progress_batches,
    )
    cnn.set_trainable(model, "finetune")
    finetune_score = cnn.train_phase(
        model,
        train_loader,
        valid_loader,
        device,
        criterion,
        args.finetune_epochs,
        args.finetune_lr,
        args.patience,
        args.progress_batches,
    )
    _, _, meta_probability, meta_indices = cnn.predict(model, meta_loader, device)
    _, _, outer_probability, outer_indices = cnn.predict(model, outer_loader, device)
    meta_ordered = np.empty((len(meta), len(RACES)), dtype=float)
    outer_ordered = np.empty((len(outer), len(RACES)), dtype=float)
    meta_ordered[np.asarray(meta_indices)] = np.asarray(meta_probability)
    outer_ordered[np.asarray(outer_indices)] = np.asarray(outer_probability)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta, outer, meta_ordered, outer_ordered, head_score, finetune_score


def save_split(path, meta_rows, outer_rows, cnn_meta, cnn_outer, svm_meta, svm_outer, metadata):
    np.savez_compressed(
        path,
        meta_files=np.asarray([row["file"] for row in meta_rows]),
        outer_files=np.asarray([row["file"] for row in outer_rows]),
        cnn_meta=cnn_meta,
        cnn_outer=cnn_outer,
        svm_meta=svm_meta,
        svm_outer=svm_outer,
        metadata=json.dumps(metadata),
    )


def load_split(path, expected_meta, expected_outer, expected_config):
    saved = np.load(path, allow_pickle=False)
    if saved["meta_files"].tolist() != [row["file"] for row in expected_meta]:
        raise RuntimeError(f"Resume artifact has wrong meta files: {path}")
    if saved["outer_files"].tolist() != [row["file"] for row in expected_outer]:
        raise RuntimeError(f"Resume artifact has wrong outer files: {path}")
    metadata = json.loads(str(saved["metadata"]))
    for key, expected in expected_config.items():
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"Resume artifact configuration mismatch for {key}: "
                f"saved={metadata.get(key)!r}, requested={expected!r}. "
                f"Use a new --out directory."
            )
    return (
        saved["cnn_meta"],
        saved["cnn_outer"],
        saved["svm_meta"],
        saved["svm_outer"],
        metadata,
    )


def log_features(cnn_probability, svm_probability):
    return np.column_stack(
        [
            np.log(np.clip(cnn_probability, 1e-7, 1.0)),
            np.log(np.clip(svm_probability, 1e-7, 1.0)),
        ]
    )


def stacker_pipeline(c_value, seed):
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=seed,
                ),
            ),
        ]
    )


def fit_stacker(x, y, colonies, meta_folds, seed, quick):
    candidates = [0.1] if quick else [0.01, 0.03, 0.1, 0.3, 1.0]
    candidate_scores = []
    for c_value in candidates:
        oof_probability = np.zeros((len(y), len(RACES)))
        for held_out in sorted(np.unique(meta_folds).tolist()):
            train = meta_folds != held_out
            test = meta_folds == held_out
            model = stacker_pipeline(c_value, seed + held_out).fit(x[train], y[train])
            probability = model.predict_proba(x[test])
            oof_probability[np.flatnonzero(test)[:, None], model.classes_.astype(int)] = probability
        grouped, truth = defaultdict(list), {}
        for colony, target, probability in zip(colonies, y, oof_probability):
            grouped[colony].append(probability)
            truth[colony] = target
        colony_ids = sorted(grouped)
        colony_truth = np.asarray([truth[colony] for colony in colony_ids])
        colony_pred = np.asarray(
            [np.mean(grouped[colony], axis=0).argmax() for colony in colony_ids]
        )
        candidate_scores.append(metric_values(colony_truth, colony_pred)["macro_f1"])
    best_index = int(np.argmax(candidate_scores))
    best_c = candidates[best_index]
    final_model = stacker_pipeline(best_c, seed).fit(x, y)
    return final_model, candidate_scores[best_index], best_c


def colony_probabilities(wing_rows, method):
    grouped, truth = defaultdict(list), {}
    for row in wing_rows:
        grouped[row["colony"]].append(row[method])
        truth[row["colony"]] = row["true_index"]
    result = []
    for colony in sorted(grouped):
        probability = np.mean(grouped[colony], axis=0)
        probability /= probability.sum()
        result.append(
            {
                "colony": colony,
                "true_index": truth[colony],
                "probability": probability,
            }
        )
    return result


def stratified_bootstrap(colony_rows, methods, replicates, seed):
    rng = np.random.default_rng(seed)
    by_class = {
        label: np.asarray(
            [index for index, row in enumerate(colony_rows) if row["true_index"] == label]
        )
        for label in range(len(RACES))
    }
    truth = np.asarray([row["true_index"] for row in colony_rows])
    predictions = {
        method: np.asarray([np.argmax(row[method]) for row in colony_rows])
        for method in methods
    }
    samples = {method: defaultdict(list) for method in methods}
    deltas = {baseline: defaultdict(list) for baseline in ("cnn", "svm", "equal")}
    for _ in range(replicates):
        selected = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in by_class.values()]
        )
        replicate_metrics = {
            method: metric_values(truth[selected], pred[selected])
            for method, pred in predictions.items()
        }
        for method in methods:
            for metric, value in replicate_metrics[method].items():
                samples[method][metric].append(value)
        for baseline in deltas:
            for metric in ("macro_f1", "balanced_accuracy", "accuracy"):
                deltas[baseline][metric].append(
                    replicate_metrics["stacking"][metric] - replicate_metrics[baseline][metric]
                )
    intervals = []
    for method in methods:
        for metric, values in samples[method].items():
            low, high = np.percentile(values, [2.5, 97.5])
            intervals.append(
                {"kind": "metric", "method": method, "reference": "", "metric": metric, "ci_low": low, "ci_high": high}
            )
    for baseline, metric_values_by_name in deltas.items():
        for metric, values in metric_values_by_name.items():
            low, high = np.percentile(values, [2.5, 97.5])
            intervals.append(
                {"kind": "paired_delta", "method": "stacking", "reference": baseline, "metric": metric, "ci_low": low, "ci_high": high}
            )
    return intervals


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=here / "GR-wing-images")
    parser.add_argument("--labels", type=Path, default=here / "master_labels.csv")
    parser.add_argument("--coordinates", type=Path, default=here / "GR-raw-coordinates.csv")
    parser.add_argument("--out", type=Path, default=here / "nested_multimodal_results")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--progress-batches", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.head_epochs = args.finetune_epochs = 1
    for path in (args.labels, args.coordinates):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if not args.images.is_dir():
        parser.error(f"Images directory not found: {args.images}")
    args.out.mkdir(parents=True, exist_ok=True)
    split_dir = args.out / "split_artifacts"
    split_dir.mkdir(exist_ok=True)

    device = cnn.choose_device(args.device)
    image_records = cnn.load_records(args.labels, args.images)
    files, landmark_x, colonies, landmark_y_text, folds = load_data(args.labels, args.coordinates)
    landmark_index = {filename: index for index, filename in enumerate(files)}
    if {row["file"] for row in image_records} != set(files):
        raise RuntimeError("Image and landmark specimens do not match")
    landmark_y = np.asarray([RACES.index(label) for label in landmark_y_text])
    landmark_metadata = {
        filename: {
            "colony": colony,
            "race": race,
            "fold": int(fold),
        }
        for filename, colony, race, fold in zip(files, colonies, landmark_y_text, folds)
    }
    for row in image_records:
        expected = landmark_metadata[row["file"]]
        for field in ("colony", "race", "fold"):
            if row[field] != expected[field]:
                raise RuntimeError(
                    f"Image/landmark metadata mismatch for {row['file']}: {field}"
                )
    unique_folds = sorted(np.unique(folds).tolist())
    fold_colonies = {
        fold: set(colonies[folds == fold].tolist()) for fold in unique_folds
    }
    if any(fold_colonies[left] & fold_colonies[right] for left in unique_folds for right in unique_folds if left < right):
        raise RuntimeError("A colony occurs in more than one predefined fold")
    print(
        f"Strict nested evaluation: wings={len(files)}, colonies={len(set(colonies))}, "
        f"folds={unique_folds}, device={device}",
        flush=True,
    )

    all_wing_rows, split_rows, stacker_rows = [], [], []
    outer_folds = unique_folds[:1] if args.quick else unique_folds
    for outer_fold in outer_folds:
        available = [fold for fold in unique_folds if fold != outer_fold]
        meta_parts, outer_parts = [], []
        for meta_fold in available:
            validation_fold = choose_validation_fold(meta_fold, available)
            train_folds = [fold for fold in available if fold not in (meta_fold, validation_fold)]
            validate_split(
                outer_fold, meta_fold, validation_fold, train_folds, fold_colonies
            )
            split_seed = args.seed + outer_fold * 100 + meta_fold
            seed_everything(split_seed)
            artifact = split_dir / f"outer_{outer_fold}_meta_{meta_fold}.npz"
            artifact_config = {
                "protocol_version": 1,
                "image_size": args.image_size,
                "head_epochs": args.head_epochs,
                "finetune_epochs": args.finetune_epochs,
                "head_lr": args.head_lr,
                "finetune_lr": args.finetune_lr,
                "patience": args.patience,
                "pretrained": not args.no_pretrained,
                "seed": split_seed,
                "quick": args.quick,
            }
            meta_records = [row for row in image_records if row["fold"] == meta_fold]
            outer_records = [row for row in image_records if row["fold"] == outer_fold]
            print(
                f"\n=== outer={outer_fold} meta={meta_fold} validation={validation_fold} "
                f"train={train_folds} ===",
                flush=True,
            )
            if artifact.exists():
                cnn_meta, cnn_outer, svm_meta, svm_outer, metadata = load_split(
                    artifact, meta_records, outer_records, artifact_config
                )
                print("Resumed:", artifact, flush=True)
            else:
                started = time.monotonic()
                meta_records, outer_records, cnn_meta, cnn_outer, head_score, finetune_score = train_cnn_pair(
                    image_records,
                    train_folds,
                    validation_fold,
                    meta_fold,
                    outer_fold,
                    args,
                    device,
                )
                search = fit_landmark_model(
                    landmark_x,
                    landmark_y,
                    folds,
                    train_folds,
                    args.quick,
                    args.n_jobs,
                    split_seed,
                )
                meta_indices = np.asarray([landmark_index[row["file"]] for row in meta_records])
                outer_indices = np.asarray([landmark_index[row["file"]] for row in outer_records])
                svm_meta = aligned_probabilities(search, landmark_x[meta_indices])
                svm_outer = aligned_probabilities(search, landmark_x[outer_indices])
                metadata = {
                    **artifact_config,
                    "outer_fold": outer_fold,
                    "meta_fold": meta_fold,
                    "validation_fold": validation_fold,
                    "train_folds": train_folds,
                    "cnn_head_validation_macro_f1": head_score,
                    "cnn_finetune_validation_macro_f1": finetune_score,
                    "svm_inner_macro_f1": search.best_score_,
                    "svm_best_params": {
                        key: (f"PCA({value.n_components})" if isinstance(value, PCA) else value)
                        for key, value in search.best_params_.items()
                    },
                    "elapsed_seconds": time.monotonic() - started,
                }
                save_split(
                    artifact,
                    meta_records,
                    outer_records,
                    cnn_meta,
                    cnn_outer,
                    svm_meta,
                    svm_outer,
                    metadata,
                )
                print("Saved resume artifact:", artifact, flush=True)
            split_rows.append(metadata)
            for row, cnn_p, svm_p in zip(meta_records, cnn_meta, svm_meta):
                meta_parts.append(
                    {
                        "file": row["file"],
                        "colony": row["colony"],
                        "true_index": RACES.index(row["race"]),
                        "meta_fold": meta_fold,
                        "cnn": cnn_p,
                        "svm": svm_p,
                    }
                )
            outer_parts.append((outer_records, cnn_outer, svm_outer))

        meta_x = log_features(
            np.stack([row["cnn"] for row in meta_parts]),
            np.stack([row["svm"] for row in meta_parts]),
        )
        meta_y = np.asarray([row["true_index"] for row in meta_parts])
        meta_fold_values = np.asarray([row["meta_fold"] for row in meta_parts])
        meta_colonies = np.asarray([row["colony"] for row in meta_parts])
        stacker, stacker_inner_score, stacker_c = fit_stacker(
            meta_x,
            meta_y,
            meta_colonies,
            meta_fold_values,
            args.seed + outer_fold,
            args.quick,
        )
        stacker_rows.append(
            {
                "outer_fold": outer_fold,
                "inner_best_colony_macro_f1": stacker_inner_score,
                "best_C": stacker_c,
                "n_meta_wings": len(meta_parts),
            }
        )
        by_file = defaultdict(lambda: defaultdict(list))
        record_by_file = {}
        for outer_records, cnn_outer, svm_outer in outer_parts:
            stack_probability = stacker.predict_proba(log_features(cnn_outer, svm_outer))
            for row, cnn_p, svm_p, stack_p in zip(
                outer_records, cnn_outer, svm_outer, stack_probability
            ):
                record_by_file[row["file"]] = row
                by_file[row["file"]]["cnn"].append(cnn_p)
                by_file[row["file"]]["svm"].append(svm_p)
                by_file[row["file"]]["equal"].append((cnn_p + svm_p) / 2)
                by_file[row["file"]]["stacking"].append(stack_p)
        for filename in sorted(by_file):
            record = record_by_file[filename]
            output = {
                "file": filename,
                "colony": record["colony"],
                "true": record["race"],
                "true_index": RACES.index(record["race"]),
                "fold": outer_fold,
            }
            for method in ("cnn", "svm", "equal", "stacking"):
                probability = np.mean(by_file[filename][method], axis=0)
                output[method] = probability / probability.sum()
            all_wing_rows.append(output)

    if args.quick:
        write_csv(args.out / "split_details.csv", split_rows, list(split_rows[0]))
        print("Quick outer-fold check completed; full summary requires all outer folds.")
        return

    methods = ("cnn", "svm", "equal", "stacking")
    summary = []
    fold_metrics = []
    per_class_rows = []
    confusion_rows = []
    for method in methods:
        wing_truth = np.asarray([row["true_index"] for row in all_wing_rows])
        wing_pred = np.asarray([np.argmax(row[method]) for row in all_wing_rows])
        wing_metrics = metric_values(wing_truth, wing_pred)
        colonies_for_method = colony_probabilities(all_wing_rows, method)
        colony_truth = np.asarray([row["true_index"] for row in colonies_for_method])
        colony_pred = np.asarray([np.argmax(row["probability"]) for row in colonies_for_method])
        colony_metrics = metric_values(colony_truth, colony_pred)
        precision, recall, class_f1, support = precision_recall_fscore_support(
            colony_truth,
            colony_pred,
            labels=range(len(RACES)),
            zero_division=0,
        )
        for index, race in enumerate(RACES):
            per_class_rows.append(
                {
                    "method": method,
                    "race": race,
                    "precision": precision[index],
                    "recall": recall[index],
                    "f1": class_f1[index],
                    "support_colonies": int(support[index]),
                }
            )
        matrix = confusion_matrix(
            colony_truth, colony_pred, labels=range(len(RACES))
        )
        for true_index, true_race in enumerate(RACES):
            for pred_index, pred_race in enumerate(RACES):
                confusion_rows.append(
                    {
                        "method": method,
                        "true": true_race,
                        "pred": pred_race,
                        "count": int(matrix[true_index, pred_index]),
                    }
                )
        summary.append(
            {
                "method": method,
                **{f"wing_{key}": value for key, value in wing_metrics.items()},
                **{f"colony_{key}": value for key, value in colony_metrics.items()},
                "n_wings": len(all_wing_rows),
                "n_colonies": len(colonies_for_method),
            }
        )
        for outer_fold in unique_folds:
            fold_rows = [row for row in all_wing_rows if row["fold"] == outer_fold]
            fold_wing_truth = np.asarray([row["true_index"] for row in fold_rows])
            fold_wing_pred = np.asarray([np.argmax(row[method]) for row in fold_rows])
            fold_wing = metric_values(fold_wing_truth, fold_wing_pred)
            fold_colonies = colony_probabilities(fold_rows, method)
            fold_colony_truth = np.asarray([row["true_index"] for row in fold_colonies])
            fold_colony_pred = np.asarray([np.argmax(row["probability"]) for row in fold_colonies])
            fold_colony = metric_values(fold_colony_truth, fold_colony_pred)
            fold_metrics.append(
                {
                    "method": method,
                    "outer_fold": outer_fold,
                    **{f"wing_{key}": value for key, value in fold_wing.items()},
                    **{f"colony_{key}": value for key, value in fold_colony.items()},
                    "n_wings": len(fold_rows),
                    "n_colonies": len(fold_colonies),
                }
            )

    colony_rows = []
    colony_maps = {
        method: {row["colony"]: row for row in colony_probabilities(all_wing_rows, method)}
        for method in methods
    }
    for colony in sorted(colony_maps[methods[0]]):
        row = {
            "colony": colony,
            "true_index": colony_maps[methods[0]][colony]["true_index"],
        }
        for method in methods:
            row[method] = colony_maps[method][colony]["probability"]
        colony_rows.append(row)
    intervals = stratified_bootstrap(
        colony_rows, methods, args.bootstrap, args.seed + 10000
    )

    flat_wings = []
    for row in all_wing_rows:
        flat = {key: row[key] for key in ("file", "colony", "true", "fold")}
        for method in methods:
            flat[f"pred_{method}"] = RACES[int(np.argmax(row[method]))]
            flat.update(
                {f"{method}_{P_FIELDS[i]}": row[method][i] for i in range(len(RACES))}
            )
        flat_wings.append(flat)
    write_csv(args.out / "nested_oof_predictions.csv", flat_wings, list(flat_wings[0]))
    write_csv(args.out / "summary.csv", summary, list(summary[0]))
    write_csv(args.out / "outer_fold_metrics.csv", fold_metrics, list(fold_metrics[0]))
    write_csv(args.out / "colony_per_class_metrics.csv", per_class_rows, list(per_class_rows[0]))
    write_csv(args.out / "colony_confusion_matrices.csv", confusion_rows, list(confusion_rows[0]))
    write_csv(args.out / "bootstrap_intervals.csv", intervals, list(intervals[0]))
    write_csv(args.out / "split_details.csv", split_rows, list(split_rows[0]))
    write_csv(args.out / "stacker_details.csv", stacker_rows, list(stacker_rows[0]))
    final = {
        "protocol": "strict_nested_colony_disjoint_cross_fitting",
        "primary_method": "stacking",
        "primary_metric": "colony_macro_f1",
        "outer_folds": unique_folds,
        "bootstrap_replicates": args.bootstrap,
        "results": summary,
    }
    (args.out / "summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("\nSTRICT NESTED RESULTS")
    print(json.dumps(final, indent=2))
    print(f"Saved results in: {args.out}")


if __name__ == "__main__":
    main()
