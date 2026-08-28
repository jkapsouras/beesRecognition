#!/usr/bin/env python3
"""Run the complete bee-wing multimodal experiment inside Kaggle."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


EXPECTED_IMAGES = 1444


def run(command):
    print("\nRunning:", " ".join(map(str, command)), flush=True)
    started = time.monotonic()
    process = subprocess.Popen(
        [str(item) for item in command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = deque(maxlen=80)
    for line in process.stdout:
        tail.append(line)
        print(line, end="", flush=True)
    code = process.wait()
    if code:
        raise RuntimeError(
            f"Command failed with exit code {code}: {command[1]}\n"
            "Last subprocess output:\n" + "".join(tail)
        )
    print(f"Completed in {(time.monotonic() - started) / 60:.1f} minutes", flush=True)


def check_gpu():
    import torch

    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator and restart the session.")
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    architectures = torch.cuda.get_arch_list()
    required = f"sm_{capability[0]}{capability[1]}"
    print("GPU:", name)
    print("GPU capability:", capability)
    print("Architectures in PyTorch:", architectures)
    if required not in architectures:
        raise RuntimeError(
            f"The installed PyTorch has no {required} kernels for {name}. "
            "Select a T4 accelerator, restart the Kaggle session, and run again."
        )
    # Availability alone does not execute a kernel; this catches binary/device
    # incompatibility before the long experiment starts.
    probe = torch.tensor([1.0], device="cuda") * 2
    print("CUDA kernel test:", probe.cpu().tolist())
    subprocess.run(["nvidia-smi"], check=True)


def discover_images(input_root):
    images = list(input_root.rglob("GR-*.dw.png"))
    print("GR wing images found:", len(images))
    if len(images) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} extracted GR wing images under {input_root}, "
            f"found {len(images)}. Attach the wing-image Kaggle Dataset."
        )
    parents = {path.parent for path in images}
    if len(parents) == 1:
        return next(iter(parents)), images
    return Path(os.path.commonpath([str(path) for path in images])), images


def validate_images(labels_path, images):
    with labels_path.open(encoding="utf-8-sig", newline="") as handle:
        labelled = {row["file"] for row in csv.DictReader(handle)}
    on_disk = {path.name for path in images}
    if labelled != on_disk:
        raise RuntimeError(
            f"Image/label mismatch: missing={len(labelled - on_disk)}, "
            f"unexpected={len(on_disk - labelled)}"
        )
    print(f"Validated {len(labelled)} labelled images")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--working-root", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--progress-batches", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--random-trials", type=int, default=5000)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    check_gpu()
    labels_path = here / "master_labels.csv"
    coordinates_path = here / "GR-raw-coordinates.csv"
    images_dir, images = discover_images(args.input_root)
    validate_images(labels_path, images)

    landmark_out = args.working_root / "landmark_svm_multimodal"
    cnn_out = args.working_root / "cnn_efficientnet_multimodal"
    fusion_out = args.working_root / "multimodal_fusion_results"
    for output in (landmark_out, cnn_out, fusion_out):
        if output.exists():
            shutil.rmtree(output)

    landmark_command = [
        sys.executable,
        here / "landmark_svm_nested_cv.py",
        "--labels", labels_path,
        "--coordinates", coordinates_path,
        "--out", landmark_out,
        "--n-jobs", args.n_jobs,
    ]
    cnn_command = [
        sys.executable,
        here / "cnn_transfer_efficientnet.py",
        "--images", images_dir,
        "--labels", labels_path,
        "--out", cnn_out,
        "--device", "cuda",
        "--batch-size", args.batch_size,
        "--workers", args.workers,
        "--progress-batches", args.progress_batches,
    ]
    if args.quick:
        landmark_command.append("--quick")
        cnn_command.append("--quick")
    run(landmark_command)
    run(cnn_command)

    # Full fusion requires matching predictions from every outer fold.
    if args.quick:
        print("Quick base-model checks completed; fusion requires the full five-fold run.")
        return
    run(
        [
            sys.executable,
            here / "multimodal_fusion.py",
            "--cnn", cnn_out / "cnn_oof_predictions.csv",
            "--landmark", landmark_out / "oof_predictions.csv",
            "--landmark-model", "svm_rbf",
            "--out", fusion_out,
            "--optimize-level", "colony",
            "--random-trials", args.random_trials,
        ]
    )
    summary = json.loads((fusion_out / "summary.json").read_text(encoding="utf-8"))
    print("\nFINAL MULTIMODAL SUMMARY")
    print(json.dumps(summary, indent=2))

    staging = args.working_root / "bees_multimodal_complete"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    shutil.copytree(landmark_out, staging / "landmark")
    shutil.copytree(cnn_out, staging / "cnn")
    shutil.copytree(fusion_out, staging / "fusion")
    archive = shutil.make_archive(
        str(args.working_root / "bees_multimodal_complete"), "zip", staging
    )
    print("\nDownload this archive:", archive)


if __name__ == "__main__":
    main()
