#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_roboflow_test.py
=========================

Υπολογίζει ΤΟΠΙΚΑ τις μετρικές ενός εκπαιδευμένου μοντέλου Roboflow,
παρακάμπτοντας το paywall του "Model Evaluation".

Τρέχει το hosted μοντέλο πάνω σε έναν φάκελο εικόνων οργανωμένο ανά κλάση
και βγάζει ό,τι χρειάζεται η διατριβή:

  * accuracy, balanced accuracy, macro-F1  ανά ΠΤΕΡΥΓΑ
  * τα ίδια ανά ΑΠΟΙΚΙΑ (πλειοψηφία στις ~6 πτέρυγες — όπως συνιστά ο Oleksa)
  * confusion matrix
  * per-class precision / recall / F1
  * αρχείο predictions.csv για περαιτέρω ανάλυση

ΡΥΘΜΙΣΗ
-------
Συμπλήρωσε ΜΟΝΟΣ ΣΟΥ το API_KEY παρακάτω (Roboflow -> Settings -> API ->
Private API Key). Μην το στείλεις σε κανέναν.

    pip install requests

ΧΡΗΣΗ
-----
    python evaluate_roboflow_test.py

ή με ορίσματα:

    python evaluate_roboflow_test.py --folder "GR-roboflow-3class/test"
    python evaluate_roboflow_test.py --folder "GR-roboflow-3class/unknown"
    python evaluate_roboflow_test.py --project bees-greece-3-classes --version 4

Ο φάκελος πρέπει να έχει έναν υποφάκελο ανά κλάση:
    test/aegean/*.png   test/cecropia/*.png   test/macedonica/*.png
"""

import argparse
import base64
import csv
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Λείπει το requests.  Τρέξε:  pip install requests")

# --------------------------------------------------------------------------- #
#  ΡΥΘΜΙΣΕΙΣ
# --------------------------------------------------------------------------- #
API_KEY = "PASTE_YOUR_PRIVATE_API_KEY_HERE"

WORKSPACE = "tsiopoulos-stavros"
PROJECT = "bees-greece-3-grouped"     # το ΝΕΟ project με το ομαδοποιημένο split
VERSION = 1

DEFAULT_FOLDER = "GR-roboflow-3class/test"   # 90 εικόνες, colony-disjoint
ENDPOINT = "https://classify.roboflow.com"   # classification API

COLONY_RE = re.compile(r"(GR[-_]\d{3,5})", re.IGNORECASE)


def colony_of(name):
    m = COLONY_RE.search(name)
    return m.group(1).upper().replace("_", "-") if m else name


def predict(img_path, project, version, api_key, retries=3):
    """Στέλνει μία εικόνα στο hosted μοντέλο, επιστρέφει (top_class, conf)."""
    with open(img_path, "rb") as f:
        payload = base64.b64encode(f.read())
    url = f"{ENDPOINT}/{project}/{version}?api_key={api_key}"
    for attempt in range(retries):
        try:
            r = requests.post(url, data=payload, timeout=40,
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
            if r.status_code != 200:
                if attempt == retries - 1:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(2 * (attempt + 1)); continue
            j = r.json()
            preds = j.get("predictions", [])
            if isinstance(preds, dict):                       # {'aegean': {...}}
                best = max(preds.items(), key=lambda kv: kv[1].get("confidence", 0))
                return best[0], float(best[1].get("confidence", 0))
            if preds:                                         # [{'class':..,'confidence':..}]
                best = max(preds, key=lambda p: p.get("confidence", 0))
                return best.get("class"), float(best.get("confidence", 0))
            if "top" in j:
                return j["top"], float(j.get("confidence", 0))
            return None, 0.0
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None, 0.0


def metrics(pairs, classes):
    tp, fp, fn = Counter(), Counter(), Counter()
    correct = 0
    for t, p in pairs:
        if t == p:
            tp[t] += 1; correct += 1
        else:
            fp[p] += 1; fn[t] += 1
    rows, f1s, recs = [], [], []
    for c in classes:
        pr = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        rc = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rows.append((c, pr, rc, f1, tp[c] + fn[c]))
        f1s.append(f1); recs.append(rc)
    return correct / len(pairs), sum(recs) / len(classes), sum(f1s) / len(classes), rows


def show(title, pairs, classes):
    acc, bal, mf1, rows = metrics(pairs, classes)
    print(f"\n  {title}   (n = {len(pairs)})")
    print(f"    accuracy = {acc:.3f}   balanced accuracy = {bal:.3f}   macro-F1 = {mf1:.3f}")
    print(f"    {'κλάση':<14}{'precision':>10}{'recall':>9}{'F1':>8}{'n':>6}")
    for c, pr, rc, f1, n in rows:
        print(f"    {c:<14}{pr:>10.3f}{rc:>9.3f}{f1:>8.3f}{n:>6d}")
    cm = Counter(pairs)
    print(f"    confusion (γραμμή = αληθές):")
    print("      " + "".join(f"{c[:9]:>11s}" for c in classes))
    for t in classes:
        print(f"    {t:<10}" + "".join(f"{cm[(t, p)]:>11d}" for p in classes))
    return acc, bal, mf1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=DEFAULT_FOLDER)
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--version", type=int, default=VERSION)
    ap.add_argument("--api-key", default=API_KEY)
    ap.add_argument("--out", default="roboflow_test_predictions.csv")
    a = ap.parse_args()

    if "PASTE_YOUR" in a.api_key:
        sys.exit("Συμπλήρωσε πρώτα το API_KEY μέσα στο script (ή δώσε --api-key).")

    root = Path(__file__).resolve().parent / a.folder
    if not root.is_dir():
        root = Path(a.folder)
    if not root.is_dir():
        sys.exit(f"Δεν βρέθηκε ο φάκελος: {a.folder}")

    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = [(c, p) for c in classes
             for p in sorted((root / c).glob("*.png")) + sorted((root / c).glob("*.jpg"))]
    if not items:
        sys.exit(f"Καμία εικόνα μέσα στο {root}")

    print("=" * 68)
    print(f"  Μοντέλο : {a.project}/{a.version}")
    print(f"  Φάκελος : {root.name}  ({len(items)} εικόνες, {len(classes)} κλάσεις)")
    print("=" * 68)

    wing, rows = [], []
    for i, (true_c, path) in enumerate(items, 1):
        pred, conf = predict(path, a.project, a.version, a.api_key)
        if pred is None:
            print(f"  ! καμία πρόβλεψη για {path.name}")
            continue
        wing.append((true_c, pred))
        rows.append({"file": path.name, "colony": colony_of(path.name),
                     "true": true_c, "pred": pred, "confidence": round(conf, 4)})
        if i % 10 == 0 or i == len(items):
            print(f"    ...{i}/{len(items)}")

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "colony", "true", "pred", "confidence"])
        w.writeheader(); w.writerows(rows)

    show("ΑΝΑ ΠΤΕΡΥΓΑ", wing, classes)

    byc = defaultdict(list); truec = {}
    for r in rows:
        byc[r["colony"]].append(r["pred"]); truec[r["colony"]] = r["true"]
    colony = [(truec[c], Counter(v).most_common(1)[0][0]) for c, v in byc.items()]
    show("ΑΝΑ ΑΠΟΙΚΙΑ (πλειοψηφία)", colony, classes)

    print(f"\n  Οι προβλέψεις αποθηκεύτηκαν στο {a.out}")
    print("  Το 'macro-F1 ανά αποικία' είναι το νούμερο που συγκρίνεται με το")
    print("  landmark branch (0,535) και το CNN branch (0,306) της διατριβής.\n")


if __name__ == "__main__":
    main()
