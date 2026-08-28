#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_roboflow_leakage.py
=========================

Ελέγχει ΑΥΤΟΜΑΤΑ αν ένα Roboflow dataset export έχει διαρροή αποικίας
(colony leakage) μεταξύ train / valid / test.

Γιατί έχει σημασία
------------------
Κάθε αποικία (colony) συνεισφέρει ~6 πτέρυγες. Αν πτέρυγες της ΙΔΙΑΣ αποικίας
βρεθούν και στο train και στο test, το μοντέλο μπορεί να αναγνωρίσει την
αποικία αντί για τη φυλή, και η ακρίβεια είναι τεχνητά διογκωμένη.

Τι κάνει
--------
Διαβάζει ΜΟΝΟ τα ονόματα των αρχείων (δεν αποσυμπιέζει τίποτα, δεν ανοίγει
εικόνες), βγάζει τον κωδικό αποικίας από το πρόθεμα (π.χ. GR-0091) και:

  1. μετράει εικόνες και αποικίες ανά split
  2. βρίσκει τις αποικίες που εμφανίζονται σε >1 split
  3. μετράει πόσες εικόνες του test/valid έχουν "αδελφή" εικόνα ίδιας
     αποικίας μέσα στο train  <-- αυτό είναι το άμεσο μέτρο διαρροής

Χρήση
-----
    python check_roboflow_leakage.py <διαδρομή>

όπου <διαδρομή> είναι είτε το .zip του Roboflow export είτε ο φάκελος στον
οποίο το αποσυμπίεσες. Μπορείς να δώσεις και πολλά μαζί:

    python check_roboflow_leakage.py v3.zip v5.zip

Χρειάζεται μόνο την τυπική βιβλιοθήκη της Python (3.7+).
"""

import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
# Το πρόθεμα αποικίας στα ονόματα του Oleksa: GR-0091-2005-TR-001-1.dw.png
# Το Roboflow προσθέτει suffix (.rf.<hash>.jpg) αλλά το πρόθεμα επιβιώνει.
COLONY_RE = re.compile(r"(GR[-_]\d{3,5})", re.IGNORECASE)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def colony_of(name: str):
    m = COLONY_RE.search(name)
    return m.group(1).upper().replace("_", "-") if m else None


def split_of(parts):
    """Βρίσκει σε ποιο split ανήκει ένα path, κοιτώντας τα τμήματά του."""
    for p in parts:
        low = p.lower()
        for s in SPLITS:
            if low == s or low.startswith(s):
                return s
    return None


def collect(source: Path):
    """Επιστρέφει {split: [(colony, cls, filename), ...]} χωρίς αποσυμπίεση."""
    rows = defaultdict(list)

    def handle(path_str):
        parts = Path(path_str).parts
        fname = parts[-1]
        if not fname.lower().endswith(IMG_EXT):
            return
        sp = split_of(parts[:-1])
        if sp is None:
            return
        cls = parts[-2] if len(parts) >= 2 else "?"
        col = colony_of(fname)
        rows[sp].append((col, cls, fname))

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            for n in z.namelist():
                handle(n)
    elif source.is_dir():
        for p in source.rglob("*"):
            if p.is_file():
                handle(str(p.relative_to(source)))
    else:
        raise SystemExit(f"Δεν βρέθηκε: {source}")
    return rows


def report(source: Path):
    print("=" * 72)
    print(f"  {source.name}")
    print("=" * 72)
    rows = collect(source)
    if not rows:
        print("  Δεν βρέθηκαν εικόνες σε φακέλους train/valid/test.")
        print("  Κατέβασε το export σε μορφή 'Folder Structure'.")
        return

    # --- 1. εικόνες & αποικίες ανά split ---
    cols = {}
    unparsed = 0
    for sp in SPLITS:
        data = rows.get(sp, [])
        c = {r[0] for r in data if r[0]}
        unparsed += sum(1 for r in data if not r[0])
        cols[sp] = c
        by_cls = defaultdict(int)
        for _, cl, _ in data:
            by_cls[cl] += 1
        if data:
            print(f"  {sp:6s} {len(data):5d} εικόνες  |  {len(c):4d} αποικίες  |  {dict(by_cls)}")
    if unparsed:
        print(f"  ΠΡΟΣΟΧΗ: {unparsed} αρχεία χωρίς αναγνωρίσιμο κωδικό αποικίας.")

    # --- 2. αποικίες σε πάνω από ένα split ---
    print("-" * 72)
    pairs = [("train", "test"), ("train", "valid"), ("valid", "test")]
    any_leak = False
    for a, b in pairs:
        if not cols.get(a) or not cols.get(b):
            continue
        shared = cols[a] & cols[b]
        status = f"{len(shared)} κοινές αποικίες" if shared else "καθαρό"
        print(f"  {a:6s} ∩ {b:6s} : {status}")
        if shared:
            any_leak = True
            print(f"           π.χ. {sorted(shared)[:8]}")

    # --- 3. άμεσο μέτρο: εικόνες test/valid με αδελφή στο train ---
    print("-" * 72)
    train_cols = cols.get("train", set())
    for sp in ("valid", "test"):
        data = [r for r in rows.get(sp, []) if r[0]]
        if not data:
            continue
        leaked = sum(1 for col, _, _ in data if col in train_cols)
        pct = 100.0 * leaked / len(data)
        print(f"  εικόνες {sp:5s} με αδελφή ίδιας αποικίας στο train: "
              f"{leaked}/{len(data)}  ({pct:.1f}%)")

    print("-" * 72)
    if any_leak:
        print("  ΣΥΜΠΕΡΑΣΜΑ: ΥΠΑΡΧΕΙ ΔΙΑΡΡΟΗ ΑΠΟΙΚΙΑΣ.")
        print("  Η ακρίβεια αυτής της έκδοσης είναι αισιόδοξα μεροληπτική:")
        print("  το μοντέλο μπορεί να αναγνωρίζει την αποικία, όχι τη φυλή.")
    else:
        print("  ΣΥΜΠΕΡΑΣΜΑ: Καμία διαρροή. Ο διαχωρισμός ανά αποικία διατηρήθηκε.")
    print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        # αν δεν δοθεί όρισμα, ψάξε zip δίπλα στο script
        here = Path(__file__).resolve().parent
        args = [str(p) for p in sorted(here.glob("*.zip"))]
        if not args:
            raise SystemExit(
                "Χρήση: python check_roboflow_leakage.py <export.zip | φάκελος>")
        print(f"(δεν δόθηκε όρισμα — βρέθηκαν {len(args)} zip δίπλα στο script)\n")
    for a in args:
        report(Path(a))
