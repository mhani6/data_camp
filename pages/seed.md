# Baseline Solution

A baseline solution is provided to help you get started.
It uses a simple **Random Forest classifier** trained on the 8 tabular features.

## Baseline Performance

| Set | ROC-AUC |
|---|---|
| Public test | ~0.97 |
| Private test | ~0.97 |

## How to Use
Download the baseline `submission.py` from the *Files* tab and submit it directly, 
or use it as a starting point for your own model.

## Ideas to Improve
- Feature engineering: add more text-based features
- Try other classifiers: `GradientBoostingClassifier`, `LogisticRegression`, `XGBClassifier`
- Tune hyperparameters with cross-validation on the training set