# How to Participate

## Task
Binary classification: predict whether an SMS message is **spam (1)** or **ham (0)**, 
evaluated with **ROC-AUC** on a held-out test set.

## Input Features
Your model receives a tabular feature matrix with the following columns:

| Feature | Description |
|---|---|
| `num_words` | Number of words in the message |
| `num_chars` | Number of characters |
| `num_uppercase` | Count of fully uppercase words |
| `num_exclamation` | Count of `!` characters |
| `num_digits` | Count of digit characters |
| `has_url` | 1 if message contains a URL, else 0 |
| `has_phone` | 1 if message contains a phone number, else 0 |
| `avg_word_length` | Average word length |

## Submission Format
Submit a single file called `submission.py` containing a `get_model` function:
```python
from sklearn.ensemble import RandomForestClassifier

def get_model():
    return RandomForestClassifier()
```

Your model must be compatible with the scikit-learn API and implement:
- `fit(X_train, y_train)`
- `predict_proba(X_test)`

## Evaluation
Submissions are scored using **ROC-AUC** on two test sets:
- **Public test set** — score visible on the leaderboard during the competition
- **Private test set** — revealed at the end of the competition