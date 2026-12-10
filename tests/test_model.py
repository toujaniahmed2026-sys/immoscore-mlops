import json

import pandas as pd
import yaml


def load_params(path="params.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_metrics(path="reports/metrics.json"):
    with open(path, "r") as f:
        return json.load(f)


def test_rmse_test_non_regression():
    """Le RMSE de test ne doit pas dépasser le plafond de promotion."""
    metrics = load_metrics()
    params = load_params()
    rmse_test = metrics["test"]["rmse"]
    rmse_max = params["promotion"]["rmse_max"]
    assert rmse_test <= rmse_max


def test_no_overfitting():
    """L'écart train/test ne doit pas dépasser le plafond de promotion."""
    metrics = load_metrics()
    params = load_params()
    rmse_train = metrics["train"]["rmse"]
    rmse_test = metrics["test"]["rmse"]
    ecart = rmse_test - rmse_train
    ecart_max = params["promotion"]["ecart_train_test_max"]
    assert ecart <= ecart_max
