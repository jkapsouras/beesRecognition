# Abstract

## Ελληνικά

Η ταξινόμηση υποειδών της μέλισσας από εικόνες πτερύγων βασίζεται συνήθως είτε
σε συνελικτικά νευρωνικά δίκτυα, τα οποία μαθαίνουν απευθείας οπτικά
χαρακτηριστικά, είτε σε γεωμετρική μορφομετρία, η οποία περιγράφει ρητά τη
διάταξη των νευρώσεων. Η βασική υπόθεση της παρούσας εργασίας είναι ότι οι δύο
αναπαραστάσεις είναι συμπληρωματικές: η σχετική αποτελεσματικότητά τους
μεταβάλλεται μεταξύ κλάσεων, καθώς αποτυπώνουν διαφορετικές πτυχές της
μορφολογίας της πτέρυγας. Προτείνουμε ένα multi-view σύστημα late fusion που
συνδυάζει τις πιθανότητες μιας ImageNet-pretrained EfficientNet-B0,
εκπαιδευμένης στις πλήρεις εικόνες, και ενός RBF-SVM, εκπαιδευμένου στις
συντεταγμένες 19 μορφομετρικών landmarks. Η αξιολόγηση πραγματοποιήθηκε σε
1.444 πτέρυγες από 244 αποικίες και πέντε κλάσεις, με αυστηρό nested
colony-disjoint cross-fitting, ώστε όλες οι πτέρυγες κάθε αποικίας να παραμένουν
αποκλειστικά σε ένα fold και το εξωτερικό test set να μη συμμετέχει σε
εκπαίδευση, preprocessing, early stopping ή επιλογή υπερπαραμέτρων. Η
EfficientNet και το SVM πέτυχαν colony macro-F1 0,575 και 0,423 αντίστοιχα.
Ακόμη και ο μη εκπαιδευόμενος ισοβαρής συνδυασμός τους αύξησε το macro-F1 σε
0,717, ενώ το regularized logistic stacking έφτασε 0,736, με balanced accuracy
0,817 και accuracy 0,725. Τα αποτελέσματα δείχνουν ότι η ρητή γεωμετρική
πληροφορία και τα end-to-end οπτικά χαρακτηριστικά παρουσιάζουν
συμπληρωματικά, εξαρτώμενα από την κλάση πρότυπα σφάλματος. Η εργασία
αναδεικνύει ότι η σύντηξη appearance–geometry αποτελεί αποτελεσματικότερη και
πιο ισορροπημένη προσέγγιση από τη μεμονωμένη χρήση CNN ή γεωμετρικής
μορφομετρίας για την αναγνώριση πληθυσμών μελισσών.

## English

Honey bee subspecies classification from wing images is commonly approached
either with convolutional neural networks that learn visual representations
directly from pixels or with geometric morphometrics that explicitly describe
wing venation geometry. This study is motivated by the hypothesis that these
representations are complementary: their relative performance varies across
classes because they capture different aspects of wing morphology. We propose
a multi-view late-fusion framework combining the class probabilities of an
ImageNet-pretrained EfficientNet-B0 trained on complete wing images and an
RBF-SVM trained on the coordinates of 19 morphometric landmarks. The framework
was evaluated on 1,444 wings from 244 colonies and five classes using strict
nested colony-disjoint cross-fitting. All wings from a colony were assigned
exclusively to one fold, and each outer test partition remained isolated from
model training, preprocessing, early stopping, calibration, and hyperparameter
selection. At the colony level, EfficientNet and the landmark SVM achieved
macro-F1 scores of 0.575 and 0.423, respectively. A parameter-free
equal-probability fusion increased macro-F1 to 0.717, while regularized logistic
stacking achieved a macro-F1 of 0.736, balanced accuracy of 0.817, and accuracy
of 0.725. These results indicate that explicit geometric information and
end-to-end appearance features exhibit complementary, class-dependent error
patterns. Their integration provides substantially more accurate and balanced
colony classification than either CNN-based image analysis or geometric
morphometrics alone, supporting appearance–geometry fusion as a promising
framework for automated honey bee population identification.
