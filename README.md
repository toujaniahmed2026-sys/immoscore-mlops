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