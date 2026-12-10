import os

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


def load_params(path="params.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_xy(split_dir):
    X_train = pd.read_csv(os.path.join(split_dir, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(split_dir, "y_train.csv")).squeeze()
    return X_train, y_train


def train_model(X_train, y_train, seed, n_estimators, model_name):
    if model_name == "foret_aleatoire":
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=seed)
    elif model_name == "regression_lineaire":
        model = LinearRegression()
    else:
        raise ValueError(f"Modèle inconnu : {model_name}")
    model.fit(X_train, y_train)
    return model


def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def main():
    params = load_params()
    seed = params["train"]["seed"]
    n_estimators = params["train"]["n_estimators"]
    model_name = params["train"]["model"]
    X_train, y_train = load_xy("data/split")
    model = train_model(X_train, y_train, seed, n_estimators, model_name)
    save_model(model, "models/model.pkl")


if __name__ == "__main__":
    main()
