#!/usr/bin/env python3
"""Colony-disjoint transfer learning on honey-bee wing images.

Uses ImageNet-pretrained EfficientNet-B0 and the fixed folds from
master_labels.csv. For outer fold k, fold (k+1) is validation, fold k is held
out for testing, and the other folds train the model. Each image is predicted
exactly once out-of-fold.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Keep downloaded model weights inside the project when no cache is configured.
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".torch-cache"))

try:
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    from torchvision.transforms import v2
except ImportError as exc:
    sys.exit(
        f"Missing dependency: {exc.name}. Install with: "
        "python3 -m pip install torch torchvision pillow numpy scikit-learn"
    )


RACES = ["macedonica", "cecropia", "carnica", "aegean", "adami"]
RACE_TO_INDEX = {race: i for i, race in enumerate(RACES)}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def image_index(root):
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    result = {}
    duplicates = set()
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.name in result:
                duplicates.add(path.name)
            else:
                result[path.name] = path
    if duplicates:
        examples = ", ".join(sorted(duplicates)[:5])
        raise ValueError(f"Duplicate image basenames under {root}: {examples}")
    return result


def load_records(labels_path, images_root):
    available = image_index(images_root)
    records, missing = [], []
    with labels_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["race"] not in RACE_TO_INDEX:
                raise ValueError(f"Unknown race {row['race']!r} for {row['file']}")
            path = available.get(row["file"])
            if path is None:
                missing.append(row["file"])
                continue
            records.append(
                {
                    "file": row["file"],
                    "path": path,
                    "colony": row["colony"],
                    "race": row["race"],
                    "fold": int(row["fold"]),
                }
            )
    if missing:
        print(f"Warning: {len(missing)} labelled images were not found", file=sys.stderr)
    if not records:
        raise ValueError("No images matched master_labels.csv")
    return records


class WingDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["path"]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, RACE_TO_INDEX[record["race"]], index


def transforms(image_size):
    # Wings are normally aligned: augmentation is intentionally conservative.
    train = v2.Compose(
        [
            v2.Resize((image_size, image_size), antialias=True),
            v2.RandomAffine(degrees=5, translate=(0.025, 0.025), scale=(0.97, 1.03)),
            v2.ColorJitter(brightness=0.08, contrast=0.08),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    evaluate = v2.Compose(
        [
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train, evaluate


def loader(records, transform, batch_size, workers, shuffle):
    return DataLoader(
        WingDataset(records, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def build_model(pretrained=True):
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    inputs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(inputs, len(RACES))
    return model


def set_trainable(model, phase):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if phase == "finetune":
        # Unfreeze only the final two EfficientNet feature stages.
        for stage in model.features[-2:]:
            for parameter in stage.parameters():
                parameter.requires_grad = True


def class_weights(records, device):
    counts = Counter(record["race"] for record in records)
    n = len(records)
    values = [n / (len(RACES) * counts[race]) for race in RACES]
    return torch.tensor(values, dtype=torch.float32, device=device)


def predict(model, data_loader, device):
    model.eval()
    truth, predicted, probabilities_out, indices = [], [], [], []
    with torch.inference_mode():
        for images, labels, batch_indices in data_loader:
            logits = model(images.to(device))
            probabilities = logits.softmax(dim=1)
            conf, pred = probabilities.max(dim=1)
            truth.extend(labels.numpy().tolist())
            predicted.extend(pred.cpu().numpy().tolist())
            probabilities_out.extend(probabilities.cpu().numpy().tolist())
            indices.extend(batch_indices.numpy().tolist())
    return truth, predicted, probabilities_out, indices


def macro_f1_indices(truth, predicted):
    return f1_score(
        truth,
        predicted,
        labels=list(range(len(RACES))),
        average="macro",
        zero_division=0,
    )


def train_phase(
    model,
    train_loader,
    valid_loader,
    device,
    criterion,
    epochs,
    lr,
    patience,
    progress_batches,
):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score, best_state, stale = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        total_loss = 0.0
        total_batches = len(train_loader)
        for batch_number, (images, labels, _) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(labels)
            if (
                batch_number == 1
                or batch_number == total_batches
                or batch_number % progress_batches == 0
            ):
                elapsed = time.monotonic() - epoch_start
                eta = elapsed / batch_number * (total_batches - batch_number)
                seen = min(batch_number * train_loader.batch_size, len(train_loader.dataset))
                running_loss = total_loss / seen
                print(
                    f"      epoch {epoch:02d}/{epochs:02d} | "
                    f"batch {batch_number:03d}/{total_batches:03d} "
                    f"({100 * batch_number / total_batches:5.1f}%) | "
                    f"loss={running_loss:.4f} | elapsed={elapsed:.0f}s | ETA={eta:.0f}s",
                    flush=True,
                )
        truth, predicted, _, _ = predict(model, valid_loader, device)
        score = macro_f1_indices(truth, predicted)
        print(
            f"      epoch {epoch:02d} complete: "
            f"loss={total_loss / len(train_loader.dataset):.4f}, "
            f"val macro-F1={score:.3f}, total={time.monotonic() - epoch_start:.0f}s",
            flush=True,
        )
        if score > best_score + 1e-5:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print("      early stopping")
                break
    model.load_state_dict(best_state)
    return best_score


def aggregate_colonies(rows):
    votes, truths = defaultdict(list), {}
    for row in rows:
        votes[row["colony"]].append(row["pred"])
        truths[row["colony"]] = row["true"]
    output = []
    for colony in sorted(votes):
        counts = Counter(votes[colony])
        pred = sorted(counts, key=lambda race: (-counts[race], race))[0]
        output.append({"colony": colony, "true": truths[colony], "pred": pred})
    return output


def metrics(truth, predicted):
    return {
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "macro_f1": f1_score(
            truth, predicted, labels=RACES, average="macro", zero_division=0
        ),
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=here / "GR-wing-images")
    parser.add_argument("--labels", type=Path, default=here / "master_labels.csv")
    parser.add_argument("--out", type=Path, default=here / "cnn_efficientnet_results")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--progress-batches",
        type=int,
        default=5,
        help="Print within-epoch progress every N training batches",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run one fold with one epoch per phase")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download/use ImageNet weights")
    args = parser.parse_args()

    if args.progress_batches < 1:
        parser.error("--progress-batches must be at least 1")

    if not args.images.is_dir():
        parser.error(f"Images directory not found: {args.images}")
    if not args.labels.is_file():
        parser.error(f"Labels file not found: {args.labels}")
    seed_everything(args.seed)
    device = choose_device(args.device)
    records = load_records(args.labels, args.images)
    folds = sorted({record["fold"] for record in records})
    if len(folds) < 3:
        parser.error("At least three folds are required")
    if args.quick:
        folds = folds[:1]
        args.head_epochs = args.finetune_epochs = 1
    args.out.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = transforms(args.image_size)
    predictions, fold_rows = [], []
    print(f"Device: {device} | images={len(records)} | colonies={len({r['colony'] for r in records})}")

    for outer_fold in folds:
        validation_fold = (outer_fold + 1) % 5
        training = [r for r in records if r["fold"] not in (outer_fold, validation_fold)]
        validation = [r for r in records if r["fold"] == validation_fold]
        testing = [r for r in records if r["fold"] == outer_fold]
        fold_start = time.monotonic()
        print(f"\n=== test fold {outer_fold}, validation fold {validation_fold}: train={len(training)}, val={len(validation)}, test={len(testing)} ===", flush=True)
        train_loader = loader(training, train_transform, args.batch_size, args.workers, True)
        valid_loader = loader(validation, eval_transform, args.batch_size, args.workers, False)
        test_loader = loader(testing, eval_transform, args.batch_size, args.workers, False)
        model = build_model(pretrained=not args.no_pretrained).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights(training, device), label_smoothing=0.05)

        print("  phase 1: classifier head")
        set_trainable(model, "head")
        head_score = train_phase(model, train_loader, valid_loader, device, criterion, args.head_epochs, args.head_lr, args.patience, args.progress_batches)
        print("  phase 2: final EfficientNet stages")
        set_trainable(model, "finetune")
        fine_score = train_phase(model, train_loader, valid_loader, device, criterion, args.finetune_epochs, args.finetune_lr, args.patience, args.progress_batches)

        truth, predicted, probabilities, indices = predict(model, test_loader, device)
        test_score = macro_f1_indices(truth, predicted)
        fold_rows.append({"test_fold": outer_fold, "validation_fold": validation_fold, "head_val_macro_f1": head_score, "finetune_val_macro_f1": fine_score, "test_wing_macro_f1": test_score})
        print(
            f"  test wing macro-F1={test_score:.3f} | "
            f"fold total={time.monotonic() - fold_start:.0f}s",
            flush=True,
        )
        for true_index, pred_index, probability, index in zip(
            truth, predicted, probabilities, indices
        ):
            record = testing[index]
            row = {
                "file": record["file"],
                "colony": record["colony"],
                "true": RACES[true_index],
                "pred": RACES[pred_index],
                "confidence": probability[pred_index],
                "fold": outer_fold,
            }
            row.update({f"p_{race}": probability[i] for i, race in enumerate(RACES)})
            predictions.append(row)
        torch.save({"model_state": model.state_dict(), "races": RACES, "fold": outer_fold, "image_size": args.image_size}, args.out / f"efficientnet_b0_fold_{outer_fold}.pt")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    wing = metrics([r["true"] for r in predictions], [r["pred"] for r in predictions])
    colonies = aggregate_colonies(predictions)
    colony = metrics([r["true"] for r in colonies], [r["pred"] for r in colonies])
    summary = {"backbone": "efficientnet_b0", **{f"wing_{k}": v for k, v in wing.items()}, **{f"colony_{k}": v for k, v in colony.items()}, "n_wings": len(predictions), "n_colonies": len(colonies), "complete_oof": len(folds) == 5}
    probability_fields = [f"p_{race}" for race in RACES]
    write_csv(
        args.out / "cnn_oof_predictions.csv",
        predictions,
        ["file", "colony", "true", "pred", "confidence", "fold", *probability_fields],
    )
    write_csv(args.out / "fold_results.csv", fold_rows, list(fold_rows[0]))
    with (args.out / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print(f"Saved results in: {args.out}")


if __name__ == "__main__":
    main()
