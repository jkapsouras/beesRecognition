# Strict nested multi-view evaluation

Το `nested_multimodal_evaluation.py` αξιολογεί προκαθορισμένο logistic stacking
με πλήρη απομόνωση των outer test colonies. Η κύρια μετρική είναι το colony
macro-F1 και η κύρια μέθοδος είναι προκαθορισμένα το `stacking`.

## Protocol

Για κάθε ένα από τα πέντε outer folds:

1. Το outer fold παραμένει ανέγγιχτο μέχρι την τελική πρόβλεψη.
2. Στα άλλα τέσσερα folds γίνονται τέσσερα cross-fitting splits.
3. Σε κάθε split, ένα fold είναι meta holdout, ένα χρησιμοποιείται μόνο για CNN
   early stopping και δύο εκπαιδεύουν CNN και landmark RBF-SVM.
4. Οι out-of-sample inner πιθανότητες εκπαιδεύουν regularized multinomial
   logistic stacking. Το `C` επιλέγεται μόνο μέσα στο outer-training partition.
5. Κάθε inner base-model pair προβλέπει το outer fold. Οι τέσσερις stacking
   πιθανότητες υπολογίζονται και κατόπιν υπολογίζεται ο μέσος όρος τους.
6. Οι τελικές μετρικές ενώνονται μόνο αφού όλα τα outer folds ολοκληρωθούν.

Κάθε βιολογική μονάδα είναι η αποικία: όλες οι πτέρυγες μιας αποικίας μένουν
πάντα στον ίδιο προκαθορισμένο fold. Το script ελέγχει programmatically ότι οι
ρόλοι κάθε split δεν έχουν κοινές αποικίες.

## Kaggle

Import το `kaggle_nested_multimodal.ipynb`, επίλεξε T4, σύνδεσε το Dataset με
τις 1.444 εικόνες και πρόσθεσε read-only `GITHUB_TOKEN` στα Kaggle Secrets.
Ξεκίνα με `QUICK = True`. Το quick run εκτελεί ένα outer fold με μία εποχή ανά
CNN phase και δεν παράγει τελικό performance estimate. Μετά κάνε νέο session,
όρισε `QUICK = False` και εκτέλεσε το πλήρες πείραμα.

Το quick run γράφει σε χωριστό `nested_multimodal_quick/`, ώστε τα artifacts
μίας εποχής να μην μπορούν να χρησιμοποιηθούν κατά λάθος από το full run. Κάθε
resume artifact ελέγχει επίσης protocol version, epochs, image size, learning
rates, pretrained mode και seed πριν φορτωθεί.

Το πλήρες run εκπαιδεύει 20 CNNs (5 outer × 4 inner) και είναι περίπου τέσσερις
φορές ακριβότερο από το προηγούμενο πενταπλό CNN experiment. Τα ολοκληρωμένα
inner splits αποθηκεύονται αμέσως ως compressed resume artifacts.

Τελικό archive:

```text
/kaggle/working/nested_multimodal_results.zip
```

Κύρια outputs:

- `summary.json` και `summary.csv`: strict outer-test metrics,
- `outer_fold_metrics.csv`: διακύμανση των metrics ανά outer fold,
- `colony_per_class_metrics.csv` και `colony_confusion_matrices.csv`: αναλυτική
  συμπεριφορά ανά υποείδος,
- `bootstrap_intervals.csv`: stratified colony-level 95% intervals και paired
  deltas του stacking έναντι CNN, SVM και equal fusion,
- `nested_oof_predictions.csv`: όλες οι outer-test πιθανότητες,
- `split_details.csv`: ακριβείς fold roles και SVM/CNN inner αποτελέσματα,
- `stacker_details.csv`: inner score και επιλεγμένο regularization ανά outer fold,
- `split_artifacts/`: predictions για ασφαλές resume μέσα στο ίδιο Kaggle storage.

## Ερμηνεία

Τα confidence intervals υπολογίζονται με stratified paired bootstrap σε επίπεδο
αποικίας. Δεν γίνεται bootstrap πτερύγων, επειδή οι πτέρυγες της ίδιας αποικίας
δεν είναι ανεξάρτητες παρατηρήσεις.

Η εξωτερική επικύρωση σε ανεξάρτητη περιοχή/χρονιά/acquisition setup παραμένει
απαραίτητη πριν από ισχυρούς ισχυρισμούς γενίκευσης πέρα από το συγκεκριμένο
dataset.
