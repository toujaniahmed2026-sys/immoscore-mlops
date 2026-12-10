import pandas as pd


def test_grlivarea_column_present():
    """La colonne GrLivArea doit être conservée dans X_test après préparation."""
    df = pd.read_csv("data/split/X_test.csv")
    assert "GrLivArea" in df.columns


def test_no_missing_values_in_x_test():
    """X_test ne doit contenir aucune valeur manquante."""
    df = pd.read_csv("data/split/X_test.csv")
    assert df.isnull().sum().sum() == 0


def test_y_test_prices_non_negative():
    """Les prix de y_test doivent être non négatifs."""
    y = pd.read_csv("data/split/y_test.csv").squeeze()
    assert (y >= 0).all()
