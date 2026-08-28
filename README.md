# beesRecognition

Reproducible classification of Greek honey-bee populations from forewing data,
using two complementary branches:

- geometric morphometrics from 19 landmarks with LDA and nested-CV SVM;
- transfer learning from wing images with ImageNet-pretrained EfficientNet-B0.

Both branches use the same colony-disjoint folds from `master_labels.csv` and
report metrics at wing and colony level. Macro-F1 and balanced accuracy are the
primary metrics because the five geographic classes are imbalanced.

The OOF class probabilities of the two branches can also be combined with
cross-fitted weighted voting or regularized stacking. See
[MULTIMODAL_FUSION_GUIDE.md](MULTIMODAL_FUSION_GUIDE.md).

## Data

The repository includes labels and landmark coordinates. Wing images are not
tracked in Git. Download `GR-wing-images.zip` from the source dataset:

- Zenodo record: <https://doi.org/10.5281/zenodo.7244070>
- file: `GR-wing-images.zip`
- MD5: `447e0aef6bc025cc3ced007fbd8c80b3`

Extract it as `GR-wing-images/` in the repository root.

## Landmark benchmark

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-landmarks.txt
.venv/bin/python landmark_svm_nested_cv.py
```

See [LANDMARK_SVM_GUIDE.md](LANDMARK_SVM_GUIDE.md) for the nested-CV design and
hyperparameter grid.

## EfficientNet transfer learning

```bash
.venv/bin/python -m pip install -r requirements-cnn.txt
.venv/bin/python cnn_transfer_efficientnet.py --quick
.venv/bin/python cnn_transfer_efficientnet.py
```

See [CNN_TRANSFER_GUIDE.md](CNN_TRANSFER_GUIDE.md) for training details and the
feature-based benchmark that the CNN is evaluated against.

For Kaggle GPU execution, import `kaggle_efficientnet.ipynb`, attach a private
Dataset containing `GR-wing-images.zip`, and add a read-only `GITHUB_TOKEN` in
Kaggle Secrets. The notebook validates the data and streams training progress.

For the complete CNN + landmark + late-fusion experiment using one Kaggle cell,
follow [KAGGLE_MULTIMODAL_COPY_PASTE.md](KAGGLE_MULTIMODAL_COPY_PASTE.md). It
validates CUDA compatibility and packages all outputs into one downloadable ZIP.

For publication-oriented evaluation of the predeclared stacker, use
`kaggle_nested_multimodal.ipynb`. Its fully nested colony-disjoint design and
outputs are documented in
[NESTED_MULTIMODAL_GUIDE.md](NESTED_MULTIMODAL_GUIDE.md).

## Current landmark results

| Model | Wing macro-F1 | Colony macro-F1 | Colony balanced accuracy | Colony accuracy |
|---|---:|---:|---:|---:|
| RBF SVM | 0.451 | 0.542 | 0.567 | 0.635 |
| LDA | 0.429 | 0.524 | 0.489 | 0.656 |
| Linear SVM | 0.424 | 0.498 | 0.519 | 0.578 |

Generated predictions, checkpoints, downloaded weights, and source images are
excluded from version control.
