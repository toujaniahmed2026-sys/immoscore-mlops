import json
import os
import subprocess

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.metrics import root_mean_squared_error, r2_score


def load_params(path="params.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model(path):
    return joblib.load(path)


def load_xy(split_dir):
    X_train = pd.read_csv(os.path.join(split_dir, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(split_dir, "y_train.csv")).squeeze()
    X_test = pd.read_csv(os.path.join(split_dir, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(split_dir, "y_test.csv")).squeeze()
    return X_train, y_train, X_test, y_test


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "rmse": float(root_mean_squared_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def save_metrics(metrics, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def main():
    params = load_params()
    model = load_model("models/model.pkl")
    X_train, y_train, X_test, y_test = load_xy("data/split")
    metrics = {
        "train": evaluate(model, X_train, y_train),
        "test": evaluate(model, X_test, y_test),
    }
    save_metrics(metrics, "reports/metrics.json")

    # Instrumentation MLflow
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    flat_params = {}
    for section, values in params.items():
        for key, value in values.items():
            flat_params[f"{section}.{key}"] = value
    train_rmse = metrics["train"]["rmse"]
    train_r2 = metrics["train"]["r2"]
    test_rmse = metrics["test"]["rmse"]
    test_r2 = metrics["test"]["r2"]
    ecart_rmse = test_rmse - train_rmse

    with mlflow.start_run():
        mlflow.log_params(flat_params)
        mlflow.log_metrics({
            "rmse_train": train_rmse,
            "r2_train": train_r2,
            "rmse_test": test_rmse,
            "r2_test": test_r2,
            "ecart_rmse": ecart_rmse,
        })
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"], registered_model_name="immoscore-price-estimator")
        mlflow.set_tag("git_commit", sha)
        mlflow.log_artifact("dvc.lock")


if __name__ == "__main__":
    main()
