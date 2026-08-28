#!/usr/bin/env python3
"""Cross-fitted late fusion of EfficientNet and landmark classifier OOF scores.

For each held-out fold, fusion parameters are fitted on the other folds and
applied to that fold. Inputs must contain genuine OOF probabilities produced
with the same colony-disjoint fold assignment.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


RACES = ["macedonica", "cecropia", "carnica", "aegean", "adami"]
P_FIELDS = [f"p_{race}" for race in RACES]


def read_probabilities(path, model=None):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if model is not None:
        rows = [row for row in rows if row.get("model") == model]
    missing = [field for field in P_FIELDS if not rows or field not in rows[0]]
    if missing:
        raise ValueError(
            f"{path} has no full probability output ({', '.join(missing)}). "
            "Rerun the updated base classifier first."
        )
    output = {}
    for row in rows:
        probability = np.asarray([float(row[field]) for field in P_FIELDS])
        if not np.all(np.isfinite(probability)) or probability.sum() <= 0:
            raise ValueError(f"Invalid probabilities for {row['file']} in {path}")
        probability = probability / probability.sum()
        output[row["file"]] = {
            "file": row["file"],
            "colony": row["colony"],
            "true": row["true"],
            "fold": int(row["fold"]),
            "pred": row["pred"],
            "p": probability,
        }
    return output


def matched_data(cnn_path, landmark_path, landmark_model):
    cnn = read_probabilities(cnn_path)
    landmark = read_probabilities(landmark_path, landmark_model)
    if set(cnn) != set(landmark):
        only_cnn = sorted(set(cnn) - set(landmark))
        only_landmark = sorted(set(landmark) - set(cnn))
        raise ValueError(
            f"Prediction files do not match: CNN-only={len(only_cnn)}, "
            f"landmark-only={len(only_landmark)}"
        )
    rows = []
    for filename in sorted(cnn):
        a, b = cnn[filename], landmark[filename]
        for field in ("colony", "true", "fold"):
            if a[field] != b[field]:
                raise ValueError(f"Metadata mismatch for {filename}: {field}")
        rows.append(
            {
                **a,
                "cnn": a["p"],
                "landmark": b["p"],
                "cnn_pred": a["pred"],
                "landmark_pred": b["pred"],
            }
        )
    return rows


def labels(rows):
    return np.asarray([RACES.index(row["true"]) for row in rows])


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=range(len(RACES)), average="macro", zero_division=0)
        ),
    }


def probabilities(rows, key):
    return np.stack([row[key] for row in rows])


def weighted(cnn, landmark, weights):
    score = cnn * weights + landmark * (1.0 - weights)
    return score / score.sum(axis=1, keepdims=True)


def hard_probabilities(rows, key):
    output = np.zeros((len(rows), len(RACES)))
    for index, row in enumerate(rows):
        output[index, RACES.index(row[key])] = 1.0
    return output


def score_weights(rows, weights, level):
    fused = weighted(probabilities(rows, "cnn"), probabilities(rows, "landmark"), weights)
    if level == "colony":
        y_true, fused = aggregate_probabilities(rows, fused)
    else:
        y_true = labels(rows)
    return metrics(y_true, fused.argmax(axis=1))["macro_f1"]


def learn_global_weight(rows, level):
    candidates = np.linspace(0.0, 1.0, 101)
    scores = [score_weights(rows, np.full(len(RACES), value), level) for value in candidates]
    return np.full(len(RACES), candidates[int(np.argmax(scores))])


def learn_class_weights(rows, level, seed, random_trials):
    # Start from the best global solution, then combine reproducible random
    # search with coordinate refinement. This avoids an intractable full grid.
    rng = np.random.default_rng(seed)
    best = learn_global_weight(rows, level)
    best_score = score_weights(rows, best, level)
    for candidate in rng.uniform(0.0, 1.0, size=(random_trials, len(RACES))):
        candidate_score = score_weights(rows, candidate, level)
        if candidate_score > best_score:
            best, best_score = candidate, candidate_score
    for step in (0.20, 0.10, 0.05, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for class_index in range(len(RACES)):
                for direction in (-step, step):
                    candidate = best.copy()
                    candidate[class_index] = np.clip(candidate[class_index] + direction, 0.0, 1.0)
                    candidate_score = score_weights(rows, candidate, level)
                    if candidate_score > best_score + 1e-12:
                        best, best_score, improved = candidate, candidate_score, True
    return best


def aggregate_probabilities(rows, probability):
    grouped, truth = defaultdict(list), {}
    for row, scores in zip(rows, probability):
        grouped[row["colony"]].append(scores)
        truth[row["colony"]] = RACES.index(row["true"])
    colonies = sorted(grouped)
    return (
        np.asarray([truth[colony] for colony in colonies]),
        np.stack([np.mean(grouped[colony], axis=0) for colony in colonies]),
    )


def stacking_features(rows):
    cnn = np.clip(probabilities(rows, "cnn"), 1e-7, 1.0)
    landmark = np.clip(probabilities(rows, "landmark"), 1e-7, 1.0)
    return np.column_stack([np.log(cnn), np.log(landmark)])


def fit_stacker(train_rows, level):
    x = stacking_features(train_rows)
    y = labels(train_rows)
    if level == "colony":
        # Average the log-probability features within each colony.
        grouped, truth = defaultdict(list), {}
        for row, feature, target in zip(train_rows, x, y):
            grouped[row["colony"]].append(feature)
            truth[row["colony"]] = target
        colonies = sorted(grouped)
        x = np.stack([np.mean(grouped[colony], axis=0) for colony in colonies])
        y = np.asarray([truth[colony] for colony in colonies])
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=5000, random_state=42
    ).fit(scaler.transform(x), y)
    return scaler, model


def stacker_predict(rows, scaler, model):
    probability = model.predict_proba(scaler.transform(stacking_features(rows)))
    output = np.zeros((len(rows), len(RACES)))
    output[:, model.classes_.astype(int)] = probability
    return output


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, default=here / "cnn_efficientnet_results" / "cnn_oof_predictions.csv")
    parser.add_argument("--landmark", type=Path, default=here / "landmark_svm_results_full" / "oof_predictions.csv")
    parser.add_argument("--landmark-model", default="svm_rbf")
    parser.add_argument("--out", type=Path, default=here / "multimodal_fusion_results")
    parser.add_argument("--optimize-level", choices=("wing", "colony"), default="colony")
    parser.add_argument("--random-trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.random_trials < 0:
        parser.error("--random-trials cannot be negative")

    rows = matched_data(args.cnn, args.landmark, args.landmark_model)
    folds = sorted({row["fold"] for row in rows})
    if len(folds) < 3:
        parser.error("At least three complete OOF folds are required")
    args.out.mkdir(parents=True, exist_ok=True)

    prediction_rows, weight_rows = [], []
    methods = (
        "cnn_hard",
        "landmark_hard",
        "cnn_soft",
        "landmark_soft",
        "equal",
        "global_weight",
        "class_weight",
        "stacking",
    )
    for outer in folds:
        train = [row for row in rows if row["fold"] != outer]
        test = [row for row in rows if row["fold"] == outer]
        cnn_test, landmark_test = probabilities(test, "cnn"), probabilities(test, "landmark")
        global_weight = learn_global_weight(train, args.optimize_level)
        class_weight = learn_class_weights(
            train, args.optimize_level, args.seed + outer, args.random_trials
        )
        scaler, stacker = fit_stacker(train, args.optimize_level)
        outputs = {
            "cnn_hard": hard_probabilities(test, "cnn_pred"),
            "landmark_hard": hard_probabilities(test, "landmark_pred"),
            "cnn_soft": cnn_test,
            "landmark_soft": landmark_test,
            "equal": weighted(cnn_test, landmark_test, np.full(len(RACES), 0.5)),
            "global_weight": weighted(cnn_test, landmark_test, global_weight),
            "class_weight": weighted(cnn_test, landmark_test, class_weight),
            "stacking": stacker_predict(test, scaler, stacker),
        }
        weight_rows.append(
            {
                "fold": outer,
                "global_cnn_weight": global_weight[0],
                **{f"cnn_weight_{race}": class_weight[i] for i, race in enumerate(RACES)},
            }
        )
        for method in methods:
            for row, probability in zip(test, outputs[method]):
                pred_index = int(np.argmax(probability))
                output = {
                    "method": method,
                    "file": row["file"],
                    "colony": row["colony"],
                    "true": row["true"],
                    "pred": RACES[pred_index],
                    "fold": outer,
                }
                output.update({P_FIELDS[i]: probability[i] for i in range(len(RACES))})
                prediction_rows.append(output)
        print(
            f"fold {outer}: global CNN weight={global_weight[0]:.2f}, "
            f"class weights={dict(zip(RACES, np.round(class_weight, 2)))}"
        )

    summary = []
    for method in methods:
        selected = [row for row in prediction_rows if row["method"] == method]
        y_wing = np.asarray([RACES.index(row["true"]) for row in selected])
        p_wing = np.asarray([[float(row[field]) for field in P_FIELDS] for row in selected])
        wing = metrics(y_wing, p_wing.argmax(axis=1))
        source_rows = [
            {"colony": row["colony"], "true": row["true"]} for row in selected
        ]
        y_colony, p_colony = aggregate_probabilities(source_rows, p_wing)
        colony = metrics(y_colony, p_colony.argmax(axis=1))
        summary.append(
            {
                "method": method,
                **{f"wing_{key}": value for key, value in wing.items()},
                **{f"colony_{key}": value for key, value in colony.items()},
                "n_wings": len(selected),
                "n_colonies": len(y_colony),
            }
        )

    write_csv(args.out / "oof_predictions.csv", prediction_rows, ["method", "file", "colony", "true", "pred", "fold", *P_FIELDS])
    write_csv(args.out / "fold_weights.csv", weight_rows, list(weight_rows[0]))
    write_csv(args.out / "summary.csv", summary, list(summary[0]))
    with (args.out / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "landmark_model": args.landmark_model,
                "optimization_level": args.optimize_level,
                "cross_fitted": True,
                "results": summary,
            },
            handle,
            indent=2,
        )
    print("\nMethod comparison (cross-fitted OOF):")
    for row in sorted(summary, key=lambda item: item["colony_macro_f1"], reverse=True):
        print(
            f"{row['method']:14s} colony macro-F1={row['colony_macro_f1']:.3f} "
            f"balanced={row['colony_balanced_accuracy']:.3f} "
            f"accuracy={row['colony_accuracy']:.3f} | "
            f"wing macro-F1={row['wing_macro_f1']:.3f}"
        )
    print(f"Saved results in: {args.out}")


if __name__ == "__main__":
    main()
