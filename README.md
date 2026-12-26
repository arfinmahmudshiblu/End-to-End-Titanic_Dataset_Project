# End-to-End Titanic Survival Prediction Project

Complete ML pipeline using `Titanic-Dataset.csv`: feature engineering, model comparison & training, evaluation with plots, FastAPI inference server, and Docker containerization.

## Project Structure

- `Titanic-Dataset.csv` — Raw dataset
- `model.py` — Feature engineering (`FamilySize`, `IsAlone`, `HasCabin`, `Title`), preprocessing pipeline, and model factory
- `train.py` — 5-fold stratified CV comparison (`logistic_regression`, `random_forest`, `gradient_boosting`), trains best model, saves `artifacts/`
- `evaluate.py` — Computes metrics (Accuracy, Precision, Recall, F1, ROC-AUC), confusion matrix, classification report, and saves plots
- `app.py` — FastAPI server (`/health`, `/predict`, `/predict/batch`, `/docs`)
- `requirements.txt` — Python dependencies
- `Dockerfile` & `.dockerignore` — Container setup

## Quickstart (Local)

```bash
# Install dependencies
pip install -r requirements.txt

# Train best model
python train.py

# Evaluate and generate plots
python evaluate.py
python app.py

# Start API server
uvicorn app:app --reload
```

Open Swagger UI at: http://127.0.0.1:8000/docs

## Run with Docker

```bash
docker build -t titanic-ml-api .
docker run -p 8000:8000 titanic-ml-api
```

## Example Prediction Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 1,
    "Name": "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
    "Sex": "female",
    "Age": 38,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 71.28,
    "Cabin": "C85",
    "Embarked": "C"
  }'
```
