# Kaggle setup for beesRecognition

## 1. Create the image Dataset

In Kaggle, select **Datasets → New Dataset** and create a private Dataset, for
example `greek-honey-bee-wings`. Upload only `GR-wing-images.zip` (241 MB).
Kaggle supports ZIP archives and exposes their extracted contents to notebooks.
Keep the Dataset private unless you have confirmed the source license and the
desired redistribution/citation policy.

The code, labels and coordinates do not need to be duplicated in this Dataset;
they are loaded from the private GitHub repository.

## 2. Create a read-only GitHub token

In GitHub create a **fine-grained personal access token**:

1. Resource owner: `jkapsouras`.
2. Repository access: **Only select repositories → beesRecognition**.
3. Repository permission: **Contents → Read-only**.
4. Do not grant write or administration permissions.

In Kaggle open **Settings → Secrets**, create `GITHUB_TOKEN`, paste the token,
and enable the secret for the notebook. Never paste the token into a code cell.

## 3. Import and configure the notebook

Upload `kaggle_efficientnet.ipynb` as a new Kaggle Notebook, then:

1. Attach the private image Dataset through **Add Input**.
2. Select **Settings → Accelerator → GPU**.
3. Keep Internet enabled so the GitHub repo and ImageNet weights can be read.
4. Run with `RUN_QUICK=True` and `RUN_FULL=False` first.

The notebook searches `/kaggle/input` recursively, expects exactly 1,444
`GR-*.dw.png` files, and confirms exact agreement with `master_labels.csv`.

## 4. Run the full experiment

After the quick run succeeds, change the first cell to:

```python
RUN_QUICK = False
RUN_FULL = True
```

Use **Save Version → Save & Run All** if you want Kaggle to continue the run
without keeping the interactive browser session open. The full experiment
trains five models and writes everything under:

```text
/kaggle/working/cnn_efficientnet_full/
```

Important outputs are `summary.json`, `fold_results.csv`,
`cnn_oof_predictions.csv`, the five `.pt` checkpoints, and a downloadable ZIP.

Record the Git commit hash printed near the top of the notebook. It identifies
the exact version of the training code used for the experiment.
