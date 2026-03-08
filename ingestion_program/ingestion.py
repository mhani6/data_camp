import json
import sys
import time
from pathlib import Path

import pandas as pd


EVAL_SETS = ["test", "private_test"]


def evaluate_model(model, X_test):
    # ROC-AUC needs probability scores, not hard predictions
    y_proba = model.predict_proba(X_test)[:, 1]
    return pd.DataFrame(y_proba, columns=["proba"])


def get_train_data(data_dir):
    data_dir = Path(data_dir)
    training_dir = data_dir / "train"
    X_train = pd.read_csv(training_dir / "train_features.csv")
    y_train = pd.read_csv(training_dir / "train_labels.csv")
    return X_train, y_train


def main(data_dir, output_dir):
    from submission import get_model

    X_train, y_train = get_train_data(data_dir)

    print("Training the model")
    model = get_model()

    start = time.time()
    model.fit(X_train, y_train.values.ravel())
    train_time = time.time() - start

    print("-" * 10)
    print("Evaluating the model")
    start = time.time()
    res = {}
    for eval_set in EVAL_SETS:
        X_test = pd.read_csv(
            Path(data_dir) / eval_set / f"{eval_set}_features.csv"
        )
        res[eval_set] = evaluate_model(model, X_test)
    test_time = time.time() - start

    print("-" * 10)
    print(f"Completed prediction. Total duration: {train_time + test_time:.2f}s")

    # Write output files
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metadata.json", "w+") as f:
        json.dump(dict(train_time=train_time, test_time=test_time), f)
    for eval_set in EVAL_SETS:
        filepath = output_dir / f"{eval_set}_predictions.csv"
        res[eval_set].to_csv(filepath, index=False)

    print("Ingestion Program finished. Moving on to scoring.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Ingestion program for codabench"
    )
    parser.add_argument("--data-dir", type=str, default="/app/input_data")
    parser.add_argument("--output-dir", type=str, default="/app/output")
    parser.add_argument("--submission-dir", type=str, default="/app/ingested_program")

    args = parser.parse_args()
    sys.path.append(args.submission_dir)
    sys.path.append(str(Path(__file__).parent.resolve()))

    main(Path(args.data_dir), Path(args.output_dir))