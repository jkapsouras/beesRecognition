# Multimodal late fusion

Το `multimodal_fusion.py` συνδυάζει τις OOF πιθανότητες της EfficientNet-B0
και του landmark RBF-SVM. Για κάθε εξωτερικό fold, τα βάρη ή το stacking model
εκπαιδεύονται στα υπόλοιπα folds και εφαρμόζονται μόνο στο held-out fold.

## 1. Παραγωγή πλήρων OOF πιθανοτήτων

Τα παλιά CSV περιέχουν μόνο την τελική πρόβλεψη και δεν αρκούν. Εκτέλεσε ξανά
τα ενημερωμένα branches:

```bash
python3 landmark_svm_nested_cv.py --out landmark_svm_results_full
python3 cnn_transfer_efficientnet.py --out cnn_efficientnet_results
```

Κάθε OOF CSV θα περιέχει πλέον τις στήλες `p_macedonica`, `p_cecropia`,
`p_carnica`, `p_aegean` και `p_adami`.

## 2. Fusion

```bash
python3 multimodal_fusion.py \
  --cnn cnn_efficientnet_results/cnn_oof_predictions.csv \
  --landmark landmark_svm_results_full/oof_predictions.csv \
  --landmark-model svm_rbf
```

Η προεπιλεγμένη βελτιστοποίηση στοχεύει το colony macro-F1. Για wing-level
στόχο χρησιμοποίησε `--optimize-level wing`.

Συγκρίνονται οκτώ μέθοδοι:

- τα αρχικά hard-vote CNN και landmark benchmarks,
- τα αντίστοιχα soft-probability baselines,
- ίσα βάρη 50/50,
- ένα κοινό εκπαιδευόμενο βάρος,
- πέντε εκπαιδευόμενα βάρη, ένα ανά κλάση,
- multinomial logistic stacking με regularization.

Τα αποτελέσματα γράφονται στο `multimodal_fusion_results/`: `summary.csv`,
`summary.json`, `fold_weights.csv` και πλήρεις `oof_predictions.csv`.

## Ερμηνεία

Τα βάρη στο `fold_weights.csv` είναι βάρη της CNN· το βάρος του landmark model
είναι `1 - cnn_weight`. Τα βάρη μαθαίνονται χωριστά ανά fold, ώστε η πρόβλεψη
ενός fold να μη χρησιμοποιείται για την επιλογή των δικών της fusion weights.

Η επιλογή μεταξύ fusion παραλλαγών από το ίδιο τελικό OOF αποτέλεσμα παραμένει
model selection. Για αυστηρή τελική εκτίμηση μετά την επιλογή μίας παραλλαγής
απαιτείται ανεξάρτητο test set ή επιπλέον εξωτερικό επίπεδο nested CV.
