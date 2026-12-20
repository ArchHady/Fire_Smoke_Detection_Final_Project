## Model comparison (test set unless marked val)

| model | params | val_macro_f1 | test_macro_f1 | test_macro_auc | test_fire_recall | test_smoke_recall |
|---|---|---|---|---|---|---|
| CNN (tuned) | 1014594 | 0.901 | 0.890 | 0.970 | 0.904 | 0.830 |
| MobileNetV2 (fine-tuned) | 2260546 | 0.875 | 0.874 | 0.960 | 0.888 | 0.825 |
| CNN (4 blocks) | 423490 | 0.833 | 0.811 | 0.910 | 0.890 | 0.828 |
| MobileNetV2 (frozen) | 2260546 | 0.817 | 0.807 | 0.917 | 0.859 | 0.710 |
| ANN (baseline) | 3180162 | 0.768 | 0.760 | 0.888 | 0.766 | 0.715 |

**Selected model:** CNN (tuned)

## Final model on the test set (tuned thresholds)

- thresholds: {"fire": 0.115, "smoke": 0.087}
- macro-F1 0.867, macro-AUC 0.970
- fire: precision 0.803, recall 0.961, F1 0.875
- smoke: precision 0.780, recall 0.958, F1 0.860
