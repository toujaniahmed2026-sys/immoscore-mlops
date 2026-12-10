import os

import pandas as pd
import yaml
from sklearn.impute import SimpleImputer


def load_params(path="params.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_data(path):
    return pd.read_csv(path)


def select_features(df, target, corr_threshold):
    corr = df.corr(numeric_only=True)[target].abs()
    features = corr[(corr > corr_threshold) & (corr.index != target)].index.tolist()
    return features + [target]


def process_missing(df, cols):
    imputer = SimpleImputer(strategy="median")
    df[cols] = imputer.fit_transform(df[cols])
    return df


def save_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def main():
    params = load_params()
    corr_threshold = params["process"]["corr_threshold"]
    df = load_data("data/raw/data.csv")
    target = "SalePrice"
    cols = select_features(df, target, corr_threshold)
    df = df[cols]
    feature_cols = [c for c in cols if c != target]
    df = process_missing(df, feature_cols)
    save_data(df, "data/processed/dataset.csv")


if __name__ == "__main__":
    main()
