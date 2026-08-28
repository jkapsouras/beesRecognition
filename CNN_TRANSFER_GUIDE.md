# EfficientNet-B0 transfer learning

Το `cnn_transfer_efficientnet.py` ταξινομεί τις εικόνες πτερύγων με
EfficientNet-B0 pretrained στο ImageNet και χρησιμοποιεί τα ίδια
colony-disjoint folds με τη μορφομετρία.

Για κάθε test fold, το επόμενο fold χρησιμοποιείται αποκλειστικά για validation
και early stopping. Τα υπόλοιπα τρία folds χρησιμοποιούνται για training. Η
εκπαίδευση έχει δύο φάσεις: αρχικά εκπαιδεύεται μόνο το classification head και
μετά γίνονται trainable τα δύο τελευταία feature stages του backbone.

## Προετοιμασία

Οι εικόνες μπορούν να βρίσκονται και σε υποφακέλους, αλλά το basename κάθε
εικόνας πρέπει να είναι μοναδικό και να συμφωνεί με τη στήλη `file` του
`master_labels.csv`.

```text
GR-wing-images/
    GR-0001-....dw.png
    GR-0002-....dw.png
master_labels.csv
cnn_transfer_efficientnet.py
```

Εγκατάσταση:

```bash
python3 -m pip install torch torchvision pillow numpy scikit-learn
```

Γρήγορος τεχνικός έλεγχος ενός fold και μίας εποχής ανά φάση:

```bash
python3 cnn_transfer_efficientnet.py --quick
```

Πλήρης εκτέλεση:

```bash
python3 cnn_transfer_efficientnet.py
```

Κατά την εκτέλεση εμφανίζονται fold, training phase, epoch, batch, ποσοστό,
τρέχον loss, elapsed time και ETA. Η προεπιλογή ενημερώνει κάθε 5 batches. Για
ενημέρωση σε κάθε batch:

```bash
python3 cnn_transfer_efficientnet.py --progress-batches 1
```

Σε Apple Silicon επιλέγεται αυτόματα το MPS, σε NVIDIA GPU το CUDA και αλλιώς
η CPU. Μπορεί να οριστεί ρητά με `--device mps`, `--device cuda` ή
`--device cpu`. Αν δεν χωρά η παρτίδα στη GPU, χρησιμοποίησε `--batch-size 16`.

Η πρώτη εκτέλεση κατεβάζει τα ImageNet weights. Το `--no-pretrained` υπάρχει
μόνο για τεχνικό έλεγχο και δεν αποτελεί το προτεινόμενο πείραμα.

## Outputs

Ο φάκελος `cnn_efficientnet_results/` περιέχει:

- `cnn_oof_predictions.csv`: πρόβλεψη κάθε test εικόνας,
- `fold_results.csv`: validation και test macro-F1 ανά fold,
- `summary.json`: wing/colony accuracy, balanced accuracy και macro-F1,
- `efficientnet_b0_fold_K.pt`: checkpoint κάθε fold.

Το πλήρες αποτέλεσμα συγκρίνεται με το RBF SVM benchmark:

| Metric | RBF SVM |
|---|---:|
| Wing macro-F1 | 0.451 |
| Colony macro-F1 | 0.542 |
| Colony balanced accuracy | 0.567 |
| Colony accuracy | 0.635 |

Το `--quick` καλύπτει μόνο ένα test fold και επομένως οι συνολικές μετρικές του
δεν είναι συγκρίσιμες με το πλήρες πενταπλό OOF αποτέλεσμα.
