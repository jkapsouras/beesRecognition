# Σύγκριση LDA και SVM στα landmarks

Το `landmark_svm_nested_cv.py` συγκρίνει τρεις classifiers πάνω στο σχήμα της
πτέρυγας:

- LDA, ως baseline γεωμετρικής μορφομετρίας,
- linear SVM,
- RBF SVM.

Κάθε πτέρυγα περιγράφεται από 19 landmarks, δηλαδή 38 αρχικές συντεταγμένες.
Το script αφαιρεί θέση, κλίμακα και περιστροφή με Generalized Procrustes
Analysis (GPA). Οι ευθυγραμμισμένες συντεταγμένες είναι τα shape features που
δίνονται στο PCA και στον classifier.

## Αρχεία εισόδου

Δίπλα στο script πρέπει να υπάρχουν:

1. `master_labels.csv`, με στήλες `file,colony,race,fold`.
2. `GR-raw-coordinates.csv`, με filename και 38 αριθμούς ανά γραμμή
   (`x,y` για καθένα από τα 19 landmarks).

Τα labels πρέπει να ανήκουν στις κλάσεις `macedonica`, `cecropia`, `carnica`,
`aegean`, `adami`. Τα folds του `master_labels.csv` θεωρούνται ήδη
colony-disjoint.

## Εγκατάσταση και εκτέλεση

```bash
python3 -m pip install numpy scikit-learn
python3 landmark_svm_nested_cv.py
```

Για γρήγορο έλεγχο της ροής με μικρό grid:

```bash
python3 landmark_svm_nested_cv.py --quick
```

Για διαφορετικές διαδρομές ή περιορισμένο parallelism:

```bash
python3 landmark_svm_nested_cv.py \
  --labels /path/to/master_labels.csv \
  --coordinates /path/to/GR-raw-coordinates.csv \
  --out /path/to/results \
  --n-jobs 4
```

Η πλήρης αναζήτηση μπορεί να χρειαστεί αρκετά λεπτά. Το `--n-jobs -1`, που
είναι η προεπιλογή, χρησιμοποιεί όλους τους διαθέσιμους πυρήνες.

## Hyperparameters

Η πλήρης εκτέλεση δοκιμάζει:

| Παράμετρος | Τιμές |
|---|---|
| PCA | χωρίς PCA, 90%, 95%, 99% διακύμανση |
| SVM `C` | 0.01, 0.1, 1, 10, 100 |
| RBF `gamma` | `scale`, 0.001, 0.01, 0.1, 1 |
| class weights | χωρίς βάρη, `balanced` |
| LDA solver | `svd`, `lsqr` |
| LDA shrinkage (`lsqr`) | none, auto, 0.1, 0.5, 0.9 |

Το grid βρίσκεται στη συνάρτηση `model_specs()` και μπορεί να επεκταθεί.

## Πώς αποφεύγεται το leakage

Η αξιολόγηση είναι nested cross-validation:

1. Ένα από τα προκαθορισμένα folds κρατιέται ως εξωτερικό test set.
2. Τα υπόλοιπα folds χρησιμοποιούνται για την επιλογή hyperparameters.
3. Το GPA consensus, το PCA, το scaling και ο classifier εκπαιδεύονται μόνο
   μέσα στο αντίστοιχο training set.
4. Το εξωτερικό fold χρησιμοποιείται μία φορά για την τελική πρόβλεψη.

Έτσι ούτε το PCA ούτε το Procrustes consensus βλέπουν το test fold κατά την
εκπαίδευση. Εφόσον τα αρχικά folds είναι colony-disjoint, οι πτέρυγες μιας
αποικίας δεν μοιράζονται μεταξύ training και test.

## Αποτελέσματα

Ο φάκελος `landmark_svm_results/` περιέχει:

- `model_summary.csv`: συνολικές μετρικές ανά μοντέλο,
- `nested_search_results.csv`: καλύτερες παράμετροι και score ανά outer fold,
- `oof_predictions.csv`: out-of-fold πρόβλεψη για κάθε πτέρυγα και μοντέλο.

Αναφέρονται accuracy, balanced accuracy και macro-F1 τόσο ανά πτέρυγα όσο και
ανά αποικία. Η πρόβλεψη αποικίας προκύπτει από πλειοψηφία των πτερύγων της.
Για άνισες κλάσεις, κύριο κριτήριο πρέπει να είναι το colony-level macro-F1.

Μια μικρή διαφορά μεταξύ μοντέλων δεν αρκεί από μόνη της για συμπέρασμα.
Χρειάζεται να εξεταστεί αν η βελτίωση εμφανίζεται σταθερά στα outer folds και
αν αφορά και τις μικρές κλάσεις `adami` και `carnica`.
