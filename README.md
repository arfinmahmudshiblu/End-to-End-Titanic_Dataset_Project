# End-to-End Titanic Survival Prediction Project

A modular machine learning project that predicts whether a Titanic passenger survived, from data preparation and model training to a Flask web app deployed with Docker.

## Dataset

The Titanic dataset contains 891 passenger records with features such as ticket class, sex, age, siblings/spouses, parents/children, fare and port of embarkation. Place the dataset at `data/Titanic-Dataset.csv`.

## Approach

- Feature engineering: passenger Title, FamilySize, IsAlone and log-transformed Fare.
- Preprocessing: median imputation and scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features.
- Models compared with 5-fold cross-validation: Logistic Regression, Random Forest and XGBoost.
- The best model is saved to `artifacts/model.pkl` and evaluated with accuracy, precision, recall, F1, ROC-AUC and a confusion matrix.

## Project structure

- `config.yaml` - paths and training settings
- `dataset.py` - data loading and feature engineering
- `model.py` - preprocessing pipelines and candidate models
- `train.py` - cross-validated model comparison and training
- `evaluate.py` - test-set evaluation
- `app.py` - Flask prediction web app
- `requirements.txt` - Python dependencies
- `Dockerfile` - container image definition
- `data/Titanic-Dataset.csv` - dataset

## How to run

```bash
pip install -r requirements.txt
python train.py
python evaluate.py
python app.py
```

Then open http://localhost:5000 in your browser.

## Docker

```bash
docker build -t titanic-app .
docker run -p 5000:5000 titanic-app
```

## Deployment

Deploy as a Docker Web Service (for example on Render's free plan) from this repository. The app reads the port from the `PORT` environment variable. Train the model first so that `artifacts/model.pkl` is available to the deployed app.
