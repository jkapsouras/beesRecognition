#!/usr/bin/env python3
"""Kaggle entry point for strict nested multimodal evaluation."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from kaggle_run_multimodal import check_gpu, discover_images, run, validate_images


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--working-root", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    check_gpu()
    labels = here / "master_labels.csv"
    images_dir, images = discover_images(args.input_root)
    validate_images(labels, images)
    output_name = "nested_multimodal_quick" if args.quick else "nested_multimodal_results"
    output = args.working_root / output_name
    command = [
        sys.executable,
        here / "nested_multimodal_evaluation.py",
        "--images", images_dir,
        "--labels", labels,
        "--coordinates", here / "GR-raw-coordinates.csv",
        "--out", output,
        "--device", "cuda",
        "--batch-size", args.batch_size,
        "--workers", args.workers,
        "--n-jobs", args.n_jobs,
        "--bootstrap", args.bootstrap,
    ]
    if args.quick:
        command.append("--quick")
    run(command)
    if args.quick:
        print("Quick nested check completed. Remove --quick for the publication run.")
        return
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    print("\nFINAL STRICT NESTED SUMMARY")
    print(json.dumps(summary, indent=2))
    archive = shutil.make_archive(
        str(args.working_root / "nested_multimodal_results"), "zip", output
    )
    print("\nDownload this archive:", archive)


if __name__ == "__main__":
    main()
