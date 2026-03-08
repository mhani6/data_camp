# Script to download the SMS Spam dataset and create the splits
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import urllib.request
import zipfile
import re

PHASE = 'dev_phase'

DATA_DIR = Path(PHASE) / 'input_data'
REF_DIR = Path(PHASE) / 'reference_data'


def make_csv(data, filepath):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(filepath, index=False)


def extract_features(text):
    """Extract tabular features from raw SMS text."""
    return {
        'num_words': len(text.split()),
        'num_chars': len(text),
        'num_uppercase': sum(1 for w in text.split() if w.isupper() and len(w) > 1),
        'num_exclamation': text.count('!'),
        'num_digits': sum(c.isdigit() for c in text),
        'has_url': int(bool(re.search(r'http\S+|www\.\S+', text, re.IGNORECASE))),
        'has_phone': int(bool(re.search(r'\b\d{7,}\b', text))),
        'avg_word_length': np.mean([len(w) for w in text.split()]) if text.split() else 0,
    }


def download_data(dest: Path):
    """Download the SMS Spam Collection dataset from UCI."""
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = dest / "sms_spam.zip"
    dest.mkdir(parents=True, exist_ok=True)

    print("Downloading SMS Spam Collection...")
    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(dest)

    zip_path.unlink()
    print("Download complete.")


def load_sms_data(data_dir: Path):
    """Load and parse the raw SMS Spam Collection file."""
    raw_file = data_dir / "SMSSpamCollection"
    rows = []
    with open(raw_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label, text = line.split('\t', 1)
            rows.append({'label': label, 'text': text})
    return pd.DataFrame(rows)


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(
        description='Download and prepare SMS spam data for the benchmark'
    )
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for splitting')
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    # Download and load raw data
    raw_dir = Path('tools') / 'raw_data'
    download_data(raw_dir)
    df = load_sms_data(raw_dir)

    # Binary encode labels: spam=1, ham=0
    df['label'] = (df['label'] == 'spam').astype(int)

    # Extract tabular features
    print("Extracting features...")
    features = df['text'].apply(extract_features)
    X = pd.DataFrame(features.tolist())
    y = df['label'].rename('label')

    # Split: 60% train / 20% public test / 20% private test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=rng, stratify=y
    )
    X_test, X_private_test, y_test, y_private_test = train_test_split(
        X_test, y_test, test_size=0.5, random_state=rng, stratify=y_test
    )

    print(f"Train:        {len(X_train)} samples  (spam: {y_train.sum()})")
    print(f"Public test:  {len(X_test)} samples  (spam: {y_test.sum()})")
    print(f"Private test: {len(X_private_test)} samples  (spam: {y_private_test.sum()})")

    # Store the data in the correct folders
    for split, X_split, y_split in [
        ('train',        X_train,        y_train),
        ('test',         X_test,         y_test),
        ('private_test', X_private_test, y_private_test),
    ]:
        split_dir = DATA_DIR / split
        make_csv(X_split, split_dir / f'{split}_features.csv')
        label_dir = split_dir if split == 'train' else REF_DIR
        make_csv(y_split, label_dir / f'{split}_labels.csv')

    print("Done. Data saved to", PHASE)