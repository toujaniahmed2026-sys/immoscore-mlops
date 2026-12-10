# immoscore-mlops

Projet ImmoScore — prédiction de prix de maisons (Kaggle House Prices).

## Notebook initial
`notebooks/house_prices_poc.ipynb` — régression RandomForest sur `SalePrice` avec graine fixée.

## Données
`inputs/data.csv` est la source brute (non committé). Une copie locale est placée dans `data/raw/data.csv` (ignorée par git via `.gitignore`).

## Utilisation avec Docker

Build de l'image :

```bash
docker build -t immoscore:v1 .
```

Exécution du pipeline avec les données montées en volume (les sorties `data/processed`, `data/split`, `models/`, `reports/` sont écrites sur l'hôte) :

```bash
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" -v "${PWD}/reports:/app/reports" immoscore:v1
```

L'image est basée sur `python:3.11-slim` épinglé par digest (voir `Dockerfile`). Les dépendances de production sont figées dans `requirements.txt` ; `jupyter` est dans `requirements-dev.txt`.

## Suivi des essais (MLflow)

Les exécutions du pipeline sont tracées avec MLflow. Avant chaque exécution, exporter l'URI de suivi :

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

Puis lancer le pipeline :

```bash
dvc repro -f
```

Chaque run enregistre dans MLflow :
- les paramètres de `params.yaml` préfixés par section (`process.corr_threshold`, `split.seed`, `train.n_estimators`, …) ;
- les métriques plates (`rmse_train`, `r2_train`, `rmse_test`, `r2_test`, `ecart_rmse`) ;
- le modèle scikit-learn (`mlflow.sklearn.log_model`, avec `skops_trusted_types` pour RandomForest) ;
- le tag `git_commit` et l'artefact `dvc.lock`.

Le serveur MLflow se lance avec :

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
```

Les répertoires `mlruns/`, `mlartifacts/` et le fichier `mlflow.db` sont ignorés par Git (voir `.gitignore`).

## Registre de modèle et promotion

Le modèle est enregistré dans MLflow sous le nom `immoscore-price-estimator`.

Règle de promotion (seuils dans `params.yaml`, bloc `promotion`) :
- `rmse_max` = 45757 : le RMSE de test ne doit pas dépasser ce plafond (non-régression).
- `ecart_train_test_max` = 9469 : l'écart train/test (RMSE_test − RMSE_train) ne doit pas dépasser ce plafond (pas de mémorisation).

Les alias sont gérés avec `MlflowClient.set_registered_model_alias` :
- `@champion` sur la version qui respecte la règle de promotion et est la meilleure selon l'atelier 8 (run 2cf78ae9c97b4005ae5ae063776932c1, version 1).
- `@challenger` sur l'autre version.

Charger le modèle champion :

```python
import mlflow.pyfunc
model = mlflow.pyfunc.load_model("models:/immoscore-price-estimator@champion")
```