# Evaluation summary

Model `3.0.0+202612161317` on the test split of Magnetic Tile Defect (Huang et al., 2020): 265 photos of 45 separate tiles.

| Metric | Test result | 95% interval |
|---|---|---|
| Defect recall | 80.4% | 62.7% to 95.2% |
| False acceptance rate (defects passed) | 19.6% | 4.8% to 37.3% |
| False rejection rate (good products rejected) | 11.9% | 5.1% to 20.6% |
| Precision | 79.6% | 60.2% to 92.4% |
| Specificity | 88.1% | 79.4% to 94.9% |
| F1 score | 80.0% | 63.7% to 90.3% |
| Accuracy | 85.3% | 77.0% to 92.5% |
| ROC-AUC (0 to 1) | 0.922 | 0.819 to 0.987 |

Of 97 defective photos, 78 were caught and 19 were missed. Of 168 good photos, 20 were wrongly rejected.

Intervals resample whole tiles, because photos of one tile are not independent. The threshold was chosen on validation data.

| Defect type | Caught | Photos | Tiles |
|---|---|---|---|
| Blowhole | 24 | 30 | 4 |
| Break | 18 | 24 | 5 |
| Crack | 12 | 12 | 2 |
| Fray | 8 | 8 | 2 |
| Uneven | 16 | 23 | 4 |

Grad-CAM check on 77 caught defects with a labelled mask: the hottest cell was on the defect in 65% of them. Picking a cell at random would score 6%.
