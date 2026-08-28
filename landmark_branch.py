#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Landmark branch: 19-landmark wing shapes -> Procrustes (GPA) -> LDA/CVA,
evaluated on the shared colony-grouped folds from master_labels.csv.
Reports wing-level and colony-level macro-F1 + confusion matrices.
"""
import csv, json
import numpy as np
from collections import defaultdict, Counter
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACES = ['macedonica','cecropia','carnica','aegean','adami']
DATA = "/mnt/user-data/uploads/GR-wing-images"
OUT  = "/home/claude/outputs"

# ---------- load master labels (file, colony, race, fold) ----------
rows = list(csv.DictReader(open(f"{OUT}/master_labels.csv", encoding="utf-8")))
label = {r['file']: r['race'] for r in rows}
colony = {r['file']: r['colony'] for r in rows}
fold = {r['file']: int(r['fold']) for r in rows}

# ---------- load 19 landmarks per wing ----------
files, X = [], []
with open(f"{DATA}/GR-raw-coordinates.csv", newline="", encoding="utf-8-sig") as f:
    rd = csv.reader(f); header = next(rd)
    for row in rd:
        fn = row[0]
        coords = np.array(row[1:], dtype=float).reshape(19, 2)  # 19 x (x,y)
        files.append(fn); X.append(coords)
X = np.stack(X)                      # (N, 19, 2)
N = len(files)

# ---------- Generalized Procrustes Analysis ----------
def center_scale(c):
    c = c - c.mean(0)
    s = np.sqrt((c**2).sum())
    return c / s

def kabsch(A, M):
    # optimal rotation aligning A onto M (both centered, unit scale)
    H = A.T @ M
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return A @ R.T

# sanity check: a rotated copy must align back
_t = center_scale(np.random.RandomState(0).rand(19, 2))
_ang = 0.7; _R = np.array([[np.cos(_ang),-np.sin(_ang)],[np.sin(_ang),np.cos(_ang)]])
assert np.allclose(kabsch(_t @ _R.T, _t), _t, atol=1e-8), "Kabsch failed"

Xc = np.stack([center_scale(c) for c in X])
mean_shape = Xc[0].copy()
for _ in range(10):
    Xa = np.stack([kabsch(c, mean_shape) for c in Xc])
    new_mean = center_scale(Xa.mean(0))
    if np.allclose(new_mean, mean_shape, atol=1e-9):
        mean_shape = new_mean; break
    mean_shape = new_mean
Xa = np.stack([kabsch(c, mean_shape) for c in Xc])   # aligned Procrustes coords
feat = Xa.reshape(N, -1)                              # (N, 38) shape variables

y = np.array([label[fn] for fn in files])
g = np.array([colony[fn] for fn in files])
fo = np.array([fold[fn] for fn in files])

# ---------- per-fold LDA, out-of-fold predictions ----------
oof_pred = np.empty(N, dtype=object)
for k in range(5):
    tr = fo != k; te = fo == k
    clf = LinearDiscriminantAnalysis(priors=np.ones(len(RACES))/len(RACES))  # uniform priors = fair to minority
    clf.fit(feat[tr], y[tr])
    oof_pred[te] = clf.predict(feat[te])

# ---------- wing-level metrics ----------
wing_f1 = f1_score(y, oof_pred, labels=RACES, average='macro')
wing_bacc = balanced_accuracy_score(y, oof_pred)
print("="*64)
print("LANDMARK BRANCH  (Procrustes + LDA, 5-fold colony-grouped)")
print("="*64)
print(f"WING-LEVEL : macro-F1 = {wing_f1:.3f}   balanced-acc = {wing_bacc:.3f}")
print(classification_report(y, oof_pred, labels=RACES, digits=3))

# ---------- colony-level aggregation (majority vote over a colony's wings) ----------
col_true, col_pred = {}, {}
votes = defaultdict(list)
for i in range(N):
    votes[g[i]].append(oof_pred[i])
    col_true[g[i]] = y[i]
for c, v in votes.items():
    col_pred[c] = Counter(v).most_common(1)[0][0]
cols = sorted(col_true)
yt = [col_true[c] for c in cols]; yp = [col_pred[c] for c in cols]
col_f1 = f1_score(yt, yp, labels=RACES, average='macro')
col_bacc = balanced_accuracy_score(yt, yp)
print("-"*64)
print(f"COLONY-LEVEL: macro-F1 = {col_f1:.3f}   balanced-acc = {col_bacc:.3f}   (n={len(cols)} colonies)")
print(classification_report(yt, yp, labels=RACES, digits=3))

# ---------- confusion matrices ----------
def plot_cm(true, pred, title, path):
    cm = confusion_matrix(true, pred, labels=RACES)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6,4.8))
    im = ax.imshow(cmn, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(RACES, rotation=45, ha='right'); ax.set_yticklabels(RACES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f"{cm[i,j]}", ha='center', va='center',
                    color='black' if cmn[i,j]<0.6 else 'white', fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04); fig.tight_layout()
    fig.savefig(path, dpi=140); plt.close(fig)

plot_cm(y, oof_pred, f"Landmark branch — wing-level (macro-F1={wing_f1:.2f})",
        f"{OUT}/cm_landmark_wing.png")
plot_cm(yt, yp, f"Landmark branch — colony-level (macro-F1={col_f1:.2f})",
        f"{OUT}/cm_landmark_colony.png")

# ---------- save out-of-fold predictions for later CNN comparison ----------
with open(f"{OUT}/landmark_oof_predictions.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["file","colony","true","pred","fold"])
    for i in range(N):
        w.writerow([files[i],g[i],y[i],oof_pred[i],fo[i]])
print("-"*64)
print("saved: cm_landmark_wing.png, cm_landmark_colony.png, landmark_oof_predictions.csv")
