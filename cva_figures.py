#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cva_figures.py
==============

Παράγει τα ΓΡΑΦΗΜΑΤΑ της γεωμετρικής μορφομετρίας, στο ύφος των
Charistos et al. (2014), χρησιμοποιώντας ΤΙΣ ΙΔΙΕΣ ετικέτες και τα ΙΔΙΑ
folds με το CNN (master_labels.csv), ώστε όλα να είναι συγκρίσιμα.

Παράγει:
  1. pca_scatter.png       PC1 vs PC2  (χωρίς γνώση ετικετών)
  2. cva_scatter.png       CV1 vs CV2  (μεγιστοποιεί τον διαχωρισμό φυλών)
  3. upgma_dendrogram.png  δενδρόγραμμα UPGMA σε αποστάσεις Mahalanobis
  4. cva_confusion.png     confusion matrix από 5-fold ομαδοποιημένη CV
  5. method_agreement.png  landmark vs CNN, δίπλα-δίπλα  (αν υπάρχουν τα CNN αρχεία)
  6. cva_oof_predictions.csv

Χρειάζεται: numpy, matplotlib, scikit-learn
    pip install numpy matplotlib scikit-learn

Χρήση:
    python cva_figures.py
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
except ImportError:
    sys.exit("Λείπει το scikit-learn.  Τρέξε:  pip install scikit-learn")

HERE = Path(__file__).resolve().parent
RACES = ["macedonica", "cecropia", "carnica", "aegean", "adami"]
GREEK = {"macedonica": "macedonica", "cecropia": "cecropia", "carnica": "carnica",
         "aegean": "αιγαιακή", "adami": "adami"}
N_LM = 19
PCA_VAR = 0.95


# --------------------------------------------------------------------------- #
#  Φόρτωση
# --------------------------------------------------------------------------- #
def load():
    lab = {}
    with open(HERE / "master_labels.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            lab[r["file"]] = (r["colony"], r["race"], int(r["fold"]))

    files, X = [], []
    with open(HERE / "GR-raw-coordinates.csv", newline="", encoding="utf-8-sig") as f:
        rd = csv.reader(f); next(rd)
        for row in rd:
            if row[0] not in lab:
                continue
            files.append(row[0])
            X.append(np.array(row[1:1 + 2 * N_LM], dtype=float).reshape(N_LM, 2))
    X = np.stack(X)
    colony = np.array([lab[f][0] for f in files])
    race = np.array([lab[f][1] for f in files])
    fold = np.array([lab[f][2] for f in files])
    print(f"φορτώθηκαν {len(files)} πτέρυγες / {len(set(colony))} αποικίες")
    return files, X, colony, race, fold


# --------------------------------------------------------------------------- #
#  Generalized Procrustes
# --------------------------------------------------------------------------- #
def center_scale(c):
    c = c - c.mean(0)
    return c / np.sqrt((c ** 2).sum())


def kabsch(A, M):
    U, _, Vt = np.linalg.svd(A.T @ M)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return A @ (Vt.T @ np.diag([1.0, d]) @ U.T).T


def gpa(X, n_iter=10):
    Xc = np.stack([center_scale(c) for c in X])
    mean = Xc[0].copy()
    for _ in range(n_iter):
        Xa = np.stack([kabsch(c, mean) for c in Xc])
        new = center_scale(Xa.mean(0))
        if np.allclose(new, mean, atol=1e-9):
            mean = new; break
        mean = new
    return np.stack([kabsch(c, mean) for c in Xc]).reshape(len(X), -1)


# --------------------------------------------------------------------------- #
#  UPGMA (χωρίς scipy)
# --------------------------------------------------------------------------- #
def upgma(D, labels):
    """D: συμμετρικός πίνακας αποστάσεων. Επιστρέφει (merges, heights)."""
    n = len(labels)
    clusters = {i: [i] for i in range(n)}
    heights = {i: 0.0 for i in range(n)}
    pos = {i: float(i) for i in range(n)}
    D = D.astype(float).copy()
    np.fill_diagonal(D, np.inf)
    tree = []
    nxt = n
    active = list(range(n))
    while len(active) > 1:
        best = None; bd = np.inf
        for a in active:
            for b in active:
                if a < b and D[a, b] < bd:
                    bd = D[a, b]; best = (a, b)
        a, b = best
        h = bd / 2.0
        tree.append((a, b, h, pos[a], pos[b], heights[a], heights[b]))
        new = nxt; nxt += 1
        na, nb = len(clusters[a]), len(clusters[b])
        newrow = np.full(nxt, np.inf)
        for c in active:
            if c in (a, b):
                continue
            newrow[c] = (na * D[a, c] + nb * D[b, c]) / (na + nb)
        D = np.pad(D, ((0, 1), (0, 1)), constant_values=np.inf)
        D[new, :len(newrow)] = newrow
        D[:len(newrow), new] = newrow
        clusters[new] = clusters[a] + clusters[b]
        heights[new] = h
        pos[new] = (pos[a] + pos[b]) / 2.0
        active = [c for c in active if c not in (a, b)] + [new]
    return tree


def draw_dendrogram(tree, labels, path, title):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for a, b, h, xa, xb, ha, hb in tree:
        ax.plot([xa, xa], [ha, h], color="#333", lw=1.6)
        ax.plot([xb, xb], [hb, h], color="#333", lw=1.6)
        ax.plot([xa, xb], [h, h], color="#333", lw=1.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([GREEK.get(l, l) for l in labels], rotation=20, ha="right")
    ax.set_ylabel("απόσταση Mahalanobis / 2")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
#  Γραφήματα
# --------------------------------------------------------------------------- #
def scatter(scores, race, path, title, xlab, ylab):
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(RACES):
        m = race == r
        if not m.any():
            continue
        ax.scatter(scores[m, 0], scores[m, 1], s=11, alpha=0.55,
                   color=cmap(i), label=f"{GREEK.get(r, r)} (n={m.sum()})",
                   edgecolors="none")
        ax.scatter(scores[m, 0].mean(), scores[m, 1].mean(), s=190, marker="X",
                   color=cmap(i), edgecolors="black", linewidths=1.1, zorder=5)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title)
    ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
    ax.legend(fontsize=8, markerscale=1.4, framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def cm_plot(true, pred, path, title, ax=None):
    idx = {r: i for i, r in enumerate(RACES)}
    cm = np.zeros((5, 5), int)
    for t, p in zip(true, pred):
        cm[idx[t], idx[p]] += 1
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(cmn, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels([GREEK.get(r, r) for r in RACES], rotation=45, ha="right")
    ax.set_yticklabels([GREEK.get(r, r) for r in RACES])
    ax.set_xlabel("πρόβλεψη"); ax.set_ylabel("αληθές"); ax.set_title(title, fontsize=10)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="black" if cmn[i, j] < 0.6 else "white")
    if own:
        fig.colorbar(im, fraction=0.046, pad=0.04)
        fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm


def macro_f1(true, pred):
    f1s = []
    for r in RACES:
        tp = sum(1 for t, p in zip(true, pred) if t == r and p == r)
        fp = sum(1 for t, p in zip(true, pred) if t != r and p == r)
        fn = sum(1 for t, p in zip(true, pred) if t == r and p != r)
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return sum(f1s) / len(RACES)


# --------------------------------------------------------------------------- #
def main():
    files, X, colony, race, fold = load()
    shape = gpa(X)
    print(f"Procrustes: {shape.shape[1]} μεταβλητές σχήματος")

    # ---- 1. PCA (χωρίς ετικέτες) ----
    pca_full = PCA(n_components=PCA_VAR, random_state=42).fit(shape)
    pcs = pca_full.transform(shape)
    ev = pca_full.explained_variance_ratio_
    print(f"PCA: {pcs.shape[1]} συνιστώσες για {PCA_VAR:.0%} διακύμανση "
          f"(PC1={ev[0]:.1%}, PC2={ev[1]:.1%})")
    scatter(pcs, race, HERE / "pca_scatter.png",
            "Γεωμετρική μορφομετρία — PCA (χωρίς γνώση ετικετών)",
            f"PC1 ({ev[0]:.1%})", f"PC2 ({ev[1]:.1%})")

    # ---- 2. CVA (με ετικέτες) ----
    cv = LDA(n_components=2).fit_transform(pcs, race)
    scatter(cv, race, HERE / "cva_scatter.png",
            "Γεωμετρική μορφομετρία — CVA (μεγιστοποιεί τον διαχωρισμό)",
            "CV1", "CV2")

    # ---- 3. UPGMA σε αποστάσεις Mahalanobis μεταξύ φυλών ----
    means = np.stack([pcs[race == r].mean(0) for r in RACES])
    Sw = np.zeros((pcs.shape[1], pcs.shape[1]))
    for r in RACES:
        d = pcs[race == r] - pcs[race == r].mean(0)
        Sw += d.T @ d
    Sw /= (len(pcs) - len(RACES))
    Si = np.linalg.pinv(Sw)
    D = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            d = means[i] - means[j]
            D[i, j] = np.sqrt(max(d @ Si @ d, 0))
    print("\nαποστάσεις Mahalanobis μεταξύ φυλών:")
    print("            " + "".join(f"{GREEK.get(r,r)[:9]:>11s}" for r in RACES))
    for i, r in enumerate(RACES):
        print(f"{GREEK.get(r,r):<12}" + "".join(f"{D[i,j]:>11.2f}" for j in range(5)))
    draw_dendrogram(upgma(D, RACES), RACES, HERE / "upgma_dendrogram.png",
                    "UPGMA στις αποστάσεις Mahalanobis (χώρος σχήματος)")

    # ---- 4. Ταξινόμηση με τα ΙΔΙΑ folds ----
    oof = np.empty(len(files), dtype=object)
    for k in range(5):
        tr, te = fold != k, fold == k
        p = PCA(n_components=PCA_VAR, random_state=42).fit(shape[tr])
        clf = LDA(priors=np.ones(len(RACES)) / len(RACES)).fit(p.transform(shape[tr]), race[tr])
        oof[te] = clf.predict(p.transform(shape[te]))
    wf1 = macro_f1(race, oof)
    cm_plot(race, oof, HERE / "cva_confusion.png",
            f"CVA — ανά πτέρυγα (macro-F1 = {wf1:.2f})")

    votes, truth = defaultdict(list), {}
    for i in range(len(files)):
        votes[colony[i]].append(oof[i]); truth[colony[i]] = race[i]
    cols = sorted(truth)
    ct = [truth[c] for c in cols]
    cp = [Counter(votes[c]).most_common(1)[0][0] for c in cols]
    cf1 = macro_f1(ct, cp)
    print(f"\nCVA: macro-F1 ανά πτέρυγα = {wf1:.3f} | ανά αποικία = {cf1:.3f} (n={len(cols)})")

    with open(HERE / "cva_oof_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "colony", "true", "pred", "fold"])
        for i in range(len(files)):
            w.writerow([files[i], colony[i], race[i], oof[i], fold[i]])

    # ---- 5. Σύγκριση με το CNN, δίπλα-δίπλα ----
    cnn = HERE / "cnn_oof_predictions_v1.csv"
    if cnn.exists():
        d = {r["file"]: (r["true"], r["pred"]) for r in csv.DictReader(open(cnn, encoding="utf-8-sig"))}
        common = [f for f in files if f in d]
        i_of = {f: i for i, f in enumerate(files)}
        lt = [race[i_of[f]] for f in common]; lp = [oof[i_of[f]] for f in common]
        nt = [d[f][0] for f in common];       np_ = [d[f][1] for f in common]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
        a = cm_plot(lt, lp, None, f"Landmark / CVA (macro-F1={macro_f1(lt,lp):.2f})", axes[0])
        b = cm_plot(nt, np_, None, f"CNN (macro-F1={macro_f1(nt,np_):.2f})", axes[1])
        fig.suptitle("Συγχέουν οι δύο μέθοδοι τους ίδιους πληθυσμούς;", fontsize=12)
        fig.tight_layout(); fig.savefig(HERE / "method_agreement.png", dpi=150); plt.close(fig)
        off = [(i, j) for i in range(5) for j in range(5) if i != j]
        x = np.array([a[i, j] for i, j in off], float)
        y = np.array([b[i, j] for i, j in off], float)
        r = np.corrcoef(x, y)[0, 1]
        print(f"συσχέτιση μοτίβου σφαλμάτων landmark vs CNN: r = {r:.3f}")

    print("\nΑρχεία: pca_scatter.png, cva_scatter.png, upgma_dendrogram.png,")
    print("        cva_confusion.png, method_agreement.png, cva_oof_predictions.csv")


if __name__ == "__main__":
    main()
