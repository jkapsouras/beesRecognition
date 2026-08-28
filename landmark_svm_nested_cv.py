#!/usr/bin/env python3
"""Nested-CV comparison of LDA and SVM classifiers on wing landmarks.

All learned transformations (Procrustes consensus, PCA, scaling and model
hyperparameters) are fitted inside each training fold. The folds in
master_labels.csv are colony-disjoint and are reused for both outer testing
and inner model selection.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        make_scorer,
    )
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
except ImportError as exc:
    sys.exit(
        f"Missing dependency: {exc.name}. "
        "Run: python3 -m pip install numpy scikit-learn"
    )


RACES = ["macedonica", "cecropia", "carnica", "aegean", "adami"]
N_LANDMARKS = 19


def center_scale(shape):
    shape = shape - shape.mean(axis=0)
    size = np.sqrt(np.square(shape).sum())
    if size <= np.finfo(float).eps:
        raise ValueError("A specimen has zero centroid size")
    return shape / size


def align_to(shape, target):
    """Kabsch alignment of one centered, unit-size shape to target."""
    u, _, vt = np.linalg.svd(shape.T @ target)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, sign]) @ u.T
    return shape @ rotation.T


class ProcrustesTransformer(BaseEstimator, TransformerMixin):
    """Learn a GPA consensus from training specimens and align new shapes."""

    def __init__(self, n_landmarks=N_LANDMARKS, max_iter=30, tolerance=1e-9):
        self.n_landmarks = n_landmarks
        self.max_iter = max_iter
        self.tolerance = tolerance

    def _shapes(self, x):
        x = np.asarray(x, dtype=float)
        expected = self.n_landmarks * 2
        if x.ndim != 2 or x.shape[1] != expected:
            raise ValueError(f"Expected an (n, {expected}) landmark matrix, got {x.shape}")
        return x.reshape(-1, self.n_landmarks, 2)

    def fit(self, x, y=None):
        shapes = np.stack([center_scale(s) for s in self._shapes(x)])
        mean = shapes[0].copy()
        for _ in range(self.max_iter):
            aligned = np.stack([align_to(s, mean) for s in shapes])
            new_mean = center_scale(aligned.mean(axis=0))
            if np.allclose(new_mean, mean, atol=self.tolerance):
                mean = new_mean
                break
            mean = new_mean
        self.mean_shape_ = mean
        return self

    def transform(self, x):
        if not hasattr(self, "mean_shape_"):
            raise RuntimeError("ProcrustesTransformer must be fitted first")
        shapes = [center_scale(s) for s in self._shapes(x)]
        return np.stack([align_to(s, self.mean_shape_) for s in shapes]).reshape(len(shapes), -1)


def load_data(labels_path, coordinates_path):
    labels = {}
    with labels_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            labels[row["file"]] = {
                "colony": row["colony"],
                "race": row["race"],
                "fold": int(row["fold"]),
            }

    files, features, colonies, races, folds = [], [], [], [], []
    malformed = []
    with coordinates_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for line_number, row in enumerate(reader, 2):
            if not row or row[0] not in labels:
                continue
            try:
                values = np.asarray(row[1 : 1 + 2 * N_LANDMARKS], dtype=float)
                if len(values) != 2 * N_LANDMARKS:
                    raise ValueError
            except ValueError:
                malformed.append((line_number, row[0]))
                continue
            meta = labels[row[0]]
            files.append(row[0])
            features.append(values)
            colonies.append(meta["colony"])
            races.append(meta["race"])
            folds.append(meta["fold"])

    if malformed:
        print(f"Warning: skipped {len(malformed)} malformed coordinate rows", file=sys.stderr)
    if not features:
        raise ValueError("No coordinate rows matched master_labels.csv")

    missing = sorted(set(labels) - set(files))
    if missing:
        print(f"Warning: {len(missing)} labelled files have no valid coordinates", file=sys.stderr)
    unknown = sorted(set(races) - set(RACES))
    if unknown:
        raise ValueError(f"Unknown race labels: {unknown}")

    return (
        np.asarray(files),
        np.asarray(features),
        np.asarray(colonies),
        np.asarray(races),
        np.asarray(folds),
    )


def model_specs(quick=False):
    pca_values = [0.95] if quick else ["passthrough", 0.90, 0.95, 0.99]
    common = {
        "pca": ["passthrough"] + [PCA(n_components=p, svd_solver="full") for p in pca_values if p != "passthrough"]
    }
    return {
        "lda": (
            LinearDiscriminantAnalysis(),
            [
                {**common, "classifier__solver": ["svd"]},
                {
                    **common,
                    "classifier__solver": ["lsqr"],
                    "classifier__shrinkage": ["auto"] if quick else [None, "auto", 0.1, 0.5, 0.9],
                },
            ],
        ),
        "svm_linear": (
            SVC(kernel="linear"),
            {
                **common,
                "classifier__C": [1.0] if quick else [0.01, 0.1, 1, 10, 100],
                "classifier__class_weight": ["balanced"] if quick else [None, "balanced"],
            },
        ),
        "svm_rbf": (
            SVC(kernel="rbf"),
            {
                **common,
                "classifier__C": [1.0] if quick else [0.01, 0.1, 1, 10, 100],
                "classifier__gamma": ["scale"] if quick else ["scale", 0.001, 0.01, 0.1, 1],
                "classifier__class_weight": ["balanced"] if quick else [None, "balanced"],
            },
        ),
    }


def jsonable_params(params):
    clean = {}
    for key, value in params.items():
        if isinstance(value, PCA):
            clean[key] = f"PCA({value.n_components})"
        elif isinstance(value, np.generic):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=RACES, average="macro", zero_division=0),
    }


def colony_predictions(rows):
    votes, truths = defaultdict(list), {}
    for row in rows:
        votes[row["colony"]].append(row["pred"])
        truths[row["colony"]] = row["true"]
    result = []
    for colony in sorted(votes):
        # Alphabetical secondary key makes exact ties reproducible.
        counts = Counter(votes[colony])
        pred = sorted(counts, key=lambda label: (-counts[label], label))[0]
        result.append({"colony": colony, "true": truths[colony], "pred": pred})
    return result


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=here / "master_labels.csv")
    parser.add_argument("--coordinates", type=Path, default=here / "GR-raw-coordinates.csv")
    parser.add_argument("--out", type=Path, default=here / "landmark_svm_results")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel GridSearchCV jobs")
    parser.add_argument("--quick", action="store_true", help="Small grid for a fast pipeline check")
    args = parser.parse_args()

    for path in (args.labels, args.coordinates):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    files, x, colonies, y, outer_folds = load_data(args.labels, args.coordinates)
    unique_folds = sorted(np.unique(outer_folds).tolist())
    if len(unique_folds) < 3:
        parser.error("At least three predefined folds are required for nested CV")
    args.out.mkdir(parents=True, exist_ok=True)

    scorer = make_scorer(f1_score, labels=RACES, average="macro", zero_division=0)
    all_predictions, search_rows = [], []
    print(f"Loaded {len(files)} wings, {len(set(colonies))} colonies, folds={unique_folds}")

    for model_name, (classifier, grid) in model_specs(args.quick).items():
        print(f"\n=== {model_name} ===")
        for outer in unique_folds:
            train = outer_folds != outer
            test = outer_folds == outer
            # Each remaining predefined fold becomes an inner validation fold.
            inner_cv = PredefinedSplit(test_fold=outer_folds[train])
            pipeline = Pipeline(
                [
                    ("procrustes", ProcrustesTransformer()),
                    ("pca", "passthrough"),
                    ("scale", StandardScaler()),
                    ("classifier", classifier),
                ]
            )
            search = GridSearchCV(
                pipeline,
                grid,
                scoring=scorer,
                cv=inner_cv,
                n_jobs=args.n_jobs,
                refit=True,
                error_score="raise",
                return_train_score=False,
            )
            search.fit(x[train], y[train])
            predicted = search.predict(x[test])
            if model_name.startswith("svm_"):
                # Calibrate the selected SVM on the predefined training folds.
                # ensemble=False then refits the selected pipeline on all outer
                # training data after producing cross-validated calibration scores.
                probability_model = CalibratedClassifierCV(
                    estimator=search.best_estimator_,
                    method="sigmoid",
                    cv=inner_cv,
                    ensemble=False,
                ).fit(x[train], y[train])
            else:
                probability_model = search.best_estimator_
            probabilities = probability_model.predict_proba(x[test])
            probability_classes = probability_model.classes_
            fold_metric = metrics(y[test], predicted)
            params = jsonable_params(search.best_params_)
            print(
                f"fold {outer}: inner={search.best_score_:.3f}, "
                f"test macro-F1={fold_metric['macro_f1']:.3f}, params={params}"
            )
            search_rows.append(
                {
                    "model": model_name,
                    "outer_fold": outer,
                    "inner_best_macro_f1": search.best_score_,
                    "outer_macro_f1": fold_metric["macro_f1"],
                    "outer_balanced_accuracy": fold_metric["balanced_accuracy"],
                    "outer_accuracy": fold_metric["accuracy"],
                    "best_params": json.dumps(params, ensure_ascii=False, sort_keys=True),
                }
            )
            for index, pred, probability in zip(
                np.flatnonzero(test), predicted, probabilities
            ):
                row = {
                        "model": model_name,
                        "file": files[index],
                        "colony": colonies[index],
                        "true": y[index],
                        "pred": pred,
                        "fold": int(outer_folds[index]),
                    }
                by_class = dict(zip(probability_classes, probability))
                row.update({f"p_{race}": by_class.get(race, 0.0) for race in RACES})
                all_predictions.append(row)

    summary = []
    for model_name in model_specs(args.quick):
        rows = [row for row in all_predictions if row["model"] == model_name]
        wing = metrics([r["true"] for r in rows], [r["pred"] for r in rows])
        colony = colony_predictions(rows)
        colony_metric = metrics([r["true"] for r in colony], [r["pred"] for r in colony])
        summary.append(
            {
                "model": model_name,
                "wing_macro_f1": wing["macro_f1"],
                "wing_balanced_accuracy": wing["balanced_accuracy"],
                "wing_accuracy": wing["accuracy"],
                "colony_macro_f1": colony_metric["macro_f1"],
                "colony_balanced_accuracy": colony_metric["balanced_accuracy"],
                "colony_accuracy": colony_metric["accuracy"],
                "n_wings": len(rows),
                "n_colonies": len(colony),
            }
        )
        print(f"\n{model_name} wing report:\n{classification_report([r['true'] for r in rows], [r['pred'] for r in rows], labels=RACES, zero_division=0)}")
        print("colony confusion matrix (rows=true, columns=pred):")
        print(confusion_matrix([r["true"] for r in colony], [r["pred"] for r in colony], labels=RACES))

    probability_fields = [f"p_{race}" for race in RACES]
    write_csv(
        args.out / "oof_predictions.csv",
        all_predictions,
        ["model", "file", "colony", "true", "pred", "fold", *probability_fields],
    )
    write_csv(
        args.out / "nested_search_results.csv",
        search_rows,
        ["model", "outer_fold", "inner_best_macro_f1", "outer_macro_f1", "outer_balanced_accuracy", "outer_accuracy", "best_params"],
    )
    write_csv(args.out / "model_summary.csv", summary, list(summary[0]))
    print(f"\nSaved results in: {args.out}")
    for row in sorted(summary, key=lambda item: item["colony_macro_f1"], reverse=True):
        print(f"{row['model']:12s} colony macro-F1={row['colony_macro_f1']:.3f} | wing macro-F1={row['wing_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
