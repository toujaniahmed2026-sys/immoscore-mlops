import os

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_params(path="params.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_data(path):
    return pd.read_csv(path)


def discretize_target(df, target, n_bins):
    df = df.copy()
    df["_price_bin"] = pd.qcut(df[target], q=n_bins, duplicates="drop")
    return df


def split_data(df, target, n_bins, test_size, seed):
    df = discretize_target(df, target, n_bins)
    X = df.drop(columns=[target, "_price_bin"])
    y = df[target]
    strat = df["_price_bin"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )
    return X_train, X_test, y_train, y_test


def save_split(X_train, X_test, y_train, y_test, base_dir):
    os.makedirs(base_dir, exist_ok=True)
    X_train.to_csv(os.path.join(base_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(base_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(base_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(base_dir, "y_test.csv"), index=False)


def main():
    params = load_params()
    test_size = params["split"]["test_size"]
    n_bins = params["split"]["n_bins"]
    seed = params["split"]["seed"]
    df = load_data("data/processed/dataset.csv")
    target = "SalePrice"
    X_train, X_test, y_train, y_test = split_data(df, target, n_bins, test_size, seed)
    save_split(X_train, X_test, y_train, y_test, "data/split")


if __name__ == "__main__":
    main()
