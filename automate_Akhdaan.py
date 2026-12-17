import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_wine_data(raw_dir=None):
    raw_dir = raw_dir or os.path.join(os.path.dirname(__file__), "wine_quality_raw")
    red_path = os.path.join(raw_dir, "winequality-red.csv")
    white_path = os.path.join(raw_dir, "winequality-white.csv")

    if os.path.exists(red_path) and os.path.exists(white_path):
        red = pd.read_csv(red_path, sep=";")
        white = pd.read_csv(white_path, sep=";")
    else:
        red_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
        white_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
        red = pd.read_csv(red_url, sep=";")
        white = pd.read_csv(white_url, sep=";")

    red["wine_type"] = "red"
    white["wine_type"] = "white"
    return pd.concat([red, white], ignore_index=True)


def preprocess_data(test_size=0.2, random_state=42, raw_dir=None, output_dir=None):
    df = load_wine_data(raw_dir)
    df = df.dropna().copy()
    df["wine_type_encoded"] = df["wine_type"].map({"red": 0, "white": 1})
    df["quality_binary"] = (df["quality"] >= 7).astype(int)

    X = df.drop(columns=["quality", "quality_binary", "wine_type"])
    y = df["quality_binary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "namadataset_preprocessing")
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train.to_numpy())
    np.save(os.path.join(output_dir, "y_test.npy"), y_test.to_numpy())
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    joblib.dump(list(X.columns), os.path.join(output_dir, "feature_names.pkl"))
    pd.DataFrame(X_train_scaled, columns=X.columns).assign(
        quality_binary=y_train.to_numpy()
    ).to_csv(os.path.join(output_dir, "wine_processed.csv"), index=False)
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as file:
        json.dump({"rows": int(len(df)), "features": list(X.columns),
                   "target": "quality_binary"}, file, indent=2)

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", nargs="?", default=None)
    parser.add_argument("output_dir", nargs="?", default=None)
    args = parser.parse_args()
    X_train, X_test, y_train, y_test = preprocess_data(
        raw_dir=args.raw_dir, output_dir=args.output_dir
    )
    print("Otomatisasi preprocessing berhasil dijalankan!")
    print(f"Ukuran data training: {X_train.shape}")
    print(f"Ukuran data testing: {X_test.shape}")
