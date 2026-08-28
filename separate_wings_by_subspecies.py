#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
separate_wings_by_subspecies.py
================================

Sorts the Greek honey-bee wing images into one folder per subspecies / race,
COPYING the files (the originals in GR-wing-images are left untouched).

Subspecies are assigned from each sample's GPS coordinates following the
geographic groupings of Charistos et al. (2014), after Ruttner (1988):

    North Greece (Macedonia & Thrace) ....... A. m. macedonica  -> "macedonica"
    Central & South Greece ................... A. m. cecropia    -> "cecropia"
    Ionian Islands & Epirus coast ............ A. m. carnica     -> "carnica"
    Aegean Islands ........................... Aegean race       -> "aegean"
    Crete .................................... A. m. adami       -> "adami"

Output layout (an ImageFolder structure, ready for Roboflow / PyTorch / Keras):

    GR-by-subspecies/
        macedonica/  GR-0045-....dw.png ...
        cecropia/    GR-0001-....dw.png ...
        carnica/     GR-0021-....dw.png ...
        aegean/      GR-0002-....dw.png ...
        adami/       GR-0019-....dw.png ...

Usage
-----
Just run it from the GR-wing-images folder:

    python separate_wings_by_subspecies.py

or point it explicitly at the pieces:

    python separate_wings_by_subspecies.py \
        --images  "C:/Users/vicpe/Desktop/GR-wing-images/GR-wing-images" \
        --csv     "C:/Users/vicpe/Desktop/GR-wing-images/GR-data.csv" \
        --out     "C:/Users/vicpe/Desktop/GR-wing-images/GR-by-subspecies"

Add --dry-run to preview the plan without copying anything.
Add --move to move instead of copy (NOT recommended; default is copy).

Requires only the Python standard library (Python 3.7+).
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
#  Subspecies assignment (coordinate-based, per Charistos et al. 2014)
# --------------------------------------------------------------------------- #
# Folder-safe short label for each subspecies/race.
SHORT = {
    "A. m. macedonica":               "macedonica",
    "A. m. cecropia":                 "cecropia",
    "A. m. carnica":                  "carnica",
    "Aegean race (near A. m. adami)": "aegean",
    "A. m. adami":                    "adami",
}


def subspecies(lat: float, lon: float) -> str:
    """Return the full subspecies/race name for a (lat, lon) in decimal degrees."""
    # --- Crete island -> A. m. adami ---
    if 34.6 <= lat <= 35.75 and 23.4 <= lon <= 26.4:
        return "A. m. adami"

    # --- Aegean islands -> Aegean race (near A. m. adami) ---
    # Kythira / Antikythira (small islands S of the Peloponnese)
    if lat < 36.45 and 22.85 <= lon <= 23.45:
        return "Aegean race (near A. m. adami)"
    # Dodecanese & SE Aegean (Karpathos, Kasos, Rhodes, Kos, Astypalaia)
    if lon >= 26.2 and lat < 37.2:
        return "Aegean race (near A. m. adami)"
    # Cyclades (Naxos / Paros / Mykonos area)
    if 37.0 <= lat <= 38.0 and 24.8 <= lon <= 25.8:
        return "Aegean race (near A. m. adami)"
    # Limnos
    if 39.7 <= lat <= 40.05 and 25.0 <= lon <= 25.45:
        return "Aegean race (near A. m. adami)"
    # Chios
    if 38.2 <= lat <= 38.6 and 25.85 <= lon <= 26.2:
        return "Aegean race (near A. m. adami)"

    # --- Ionian islands + far-west (Epirus) coast -> A. m. carnica ---
    if lon < 21.0 and lat >= 37.4:
        return "A. m. carnica"

    # --- North Greece (Macedonia + Thrace) -> A. m. macedonica ---
    # Cutoff at 40.05 N keeps the Thessaly plain (Elassona/Larissa, ~40.0 N,
    # listed by Charistos under Central Greece) with cecropia, while true
    # Macedonia (Halkidiki/Thessaloniki, >=40.09 N) and Thrace stay macedonica.
    if lat >= 40.05:
        return "A. m. macedonica"

    # --- Everything else: Central & South Greece mainland -> A. m. cecropia ---
    return "A. m. cecropia"


# --------------------------------------------------------------------------- #
#  Path resolution
# --------------------------------------------------------------------------- #
def resolve_defaults():
    """Guess sensible default paths based on where this script lives."""
    here = Path(__file__).resolve().parent

    # Look for the images folder + CSV near the script.
    img_candidates = [
        here / "GR-wing-images",
        here,
        here.parent / "GR-wing-images",
    ]
    images = next((p for p in img_candidates
                   if p.is_dir() and any(p.glob("GR-*.png"))), img_candidates[0])

    csv_candidates = [here / "GR-data.csv", here.parent / "GR-data.csv"]
    csv_path = next((p for p in csv_candidates if p.is_file()), csv_candidates[0])

    out = here / "GR-by-subspecies"
    return images, csv_path, out


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    d_images, d_csv, d_out = resolve_defaults()

    ap = argparse.ArgumentParser(
        description="Copy honey-bee wing images into per-subspecies folders.")
    ap.add_argument("--images", type=Path, default=d_images,
                    help="Folder containing the GR-*.dw.png wing images.")
    ap.add_argument("--csv", type=Path, default=d_csv,
                    help="GR-data.csv with file,sample,latitude,longitude,... columns.")
    ap.add_argument("--out", type=Path, default=d_out,
                    help="Destination folder for the per-subspecies subfolders.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show the plan and counts without copying anything.")
    ap.add_argument("--move", action="store_true",
                    help="Move files instead of copying (default: copy).")
    args = ap.parse_args()

    print("=" * 64)
    print("  Greek honey-bee wing images  ->  per-subspecies folders")
    print("=" * 64)
    print(f"  Images source : {args.images}")
    print(f"  Mapping CSV   : {args.csv}")
    print(f"  Output folder : {args.out}")
    print(f"  Mode          : {'MOVE' if args.move else 'COPY (originals kept)'}"
          f"{'   [DRY RUN]' if args.dry_run else ''}")
    print("-" * 64)

    # --- sanity checks ---
    if not args.csv.is_file():
        sys.exit(f"ERROR: CSV not found: {args.csv}\n"
                 f"Pass the correct path with --csv.")
    if not args.images.is_dir():
        sys.exit(f"ERROR: images folder not found: {args.images}\n"
                 f"Pass the correct path with --images.")

    # --- read mapping from CSV ---
    plan = {}          # filename -> short label
    needed = ("file", "latitude", "longitude")
    with args.csv.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in needed if c not in reader.fieldnames]
        if missing:
            sys.exit(f"ERROR: CSV is missing column(s): {missing}\n"
                     f"Found columns: {reader.fieldnames}")
        for row in reader:
            try:
                lat = float(row["latitude"]); lon = float(row["longitude"])
            except (TypeError, ValueError):
                continue
            plan[row["file"].strip()] = SHORT[subspecies(lat, lon)]

    print(f"  Rows in CSV   : {len(plan)} image filenames mapped")

    # --- match against files actually on disk ---
    on_disk = {p.name: p for p in args.images.glob("*.png")}
    print(f"  PNGs on disk  : {len(on_disk)}")

    in_csv_not_disk = sorted(set(plan) - set(on_disk))
    on_disk_not_csv = sorted(set(on_disk) - set(plan))
    if in_csv_not_disk:
        print(f"  WARNING: {len(in_csv_not_disk)} file(s) in CSV but missing on disk"
              f" (e.g. {in_csv_not_disk[:3]})")
    if on_disk_not_csv:
        print(f"  WARNING: {len(on_disk_not_csv)} file(s) on disk but not in CSV"
              f" (skipped; e.g. {on_disk_not_csv[:3]})")

    # --- per-class counts ---
    counts = {}
    for fn in on_disk:
        if fn in plan:
            counts[plan[fn]] = counts.get(plan[fn], 0) + 1
    print("-" * 64)
    print("  Planned images per subspecies folder:")
    for label in ("macedonica", "cecropia", "carnica", "aegean", "adami"):
        print(f"      {label:12s} : {counts.get(label, 0):4d}")
    total = sum(counts.values())
    print(f"      {'TOTAL':12s} : {total:4d}")
    print("-" * 64)

    if args.dry_run:
        print("  DRY RUN — nothing was copied. Re-run without --dry-run to execute.")
        return

    # --- create folders & copy ---
    args.out.mkdir(parents=True, exist_ok=True)
    for label in counts:
        (args.out / label).mkdir(exist_ok=True)

    done = 0
    for fn, src in on_disk.items():
        label = plan.get(fn)
        if label is None:
            continue
        dst = args.out / label / fn
        if args.move:
            shutil.move(str(src), str(dst))
        else:
            shutil.copy2(str(src), str(dst))
        done += 1
        if done % 200 == 0:
            print(f"      ...{done}/{total} processed")

    print("-" * 64)
    verb = "moved" if args.move else "copied"
    print(f"  DONE: {done} image(s) {verb} into {args.out}")
    print("=" * 64)


if __name__ == "__main__":
    main()
