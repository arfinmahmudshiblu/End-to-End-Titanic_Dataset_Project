# 🚢 End-to-End Titanic Survival Prediction Project

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Flask](https://img.shields.io/badge/Flask-web%20app-black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-machine%20learning-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-green)
![Docker](https://img.shields.io/badge/Docker-containerised-2496ED)

## 📌 Overview

This project predicts whether a passenger aboard the RMS Titanic survived, using a complete end-to-end machine learning workflow: data loading and feature engineering, preprocessing pipelines, cross-validated model comparison, evaluation, and a Flask web application packaged with Docker for deployment.

The code is organised into small, single-purpose modules so each stage of the pipeline can be read, tested and reused independently.

## 📊 Dataset

The Titanic dataset contains **891 passenger records**. Of these, **342 passengers survived** and 549 did not.

| Feature | Description |
| --- | --- |
| `Pclass` | Ticket class (1 = first, 2 = second, 3 = third) |
| `Sex` | Passenger sex |
| `Age` | Age in years |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Fare` | Passenger fare |
| `Embarked` | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |
| `Survived` | Target variable (1 = survived, 0 = did not survive) |

### Missing values

| Column | Missing values |
| --- | ---: |
| `Age` | 177 |
| `Cabin` | 687 |
| `Embarked` | 2 |

Missing values are handled inside the preprocessing pipeline (median imputation for numeric features, most-frequent imputation for categorical features), so no rows need to be dropped. The dataset is expected at `data/Titanic-Dataset.csv` (see `config.yaml`).

## 🛠️ Features engineered

- **Title** — extracted from the passenger `Name` (for example Mr, Mrs, Miss, Master), with rare titles grouped together.
- **FamilySize** — `SibSp + Parch + 1`.
- **IsAlone** — 1 if the passenger travelled alone, otherwise 0.
- **Log Fare** — `log1p` transformation to reduce the skew of ticket fares.

Preprocessing is built with scikit-learn `ColumnTransformer`:

- Numeric features: median imputation, then standard scaling.
- Categorical features: most-frequent imputation, then one-hot encoding (unknown categories ignored).

## 🤖 Models compared

Three candidate models are compared using **5-fold stratified cross-validation** on the training split:

| Model | Notes |
| --- | --- |
| Logistic Regression | Linear baseline, `max_iter=1000` |
| Random Forest | 300 trees |
| XGBoost | Gradient-boosted trees, log-loss evaluation |

The best model by cross-validated accuracy is retrained on the full training set and saved to `artifacts/model.pkl`. The data is split with stratification (80% train / 20% test, `random_state=42`).

## 🗂️ Project structure

```text
End-to-End-Titanic_Dataset_Project/
├── config.yaml          # Paths and training settings
├── dataset.py           # Data loading and feature engineering
├── model.py             # Preprocessing pipelines and candidate models
├── train.py             # Cross-validated model comparison and training
├── evaluate.py          # Test-set evaluation metrics
├── app.py               # Flask prediction web app
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container image definition
├── data/
│   └── Titanic-Dataset.csv
├── artifacts/
│   └── model.pkl        # Trained model (created by train.py)
└── README.md
```

## ▶️ How to run

1. Clone the repository:

   ```bash
   git clone https://github.com/arfinmahmudshiblu/End-to-End-Titanic_Dataset_Project.git
   cd End-to-End-Titanic_Dataset_Project
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Make sure the dataset is available at `data/Titanic-Dataset.csv`.

4. Train and compare the models:

   ```bash
   python train.py
   ```

5. Evaluate the saved model on the held-out test set:

   ```bash
   python evaluate.py
   ```

6. Start the web app:

   ```bash
   python app.py
   ```

7. Open <http://localhost:5000> in your browser, enter the passenger details, and get a survival probability.

## 🐳 Docker and Render deployment

Build and run the app locally with Docker:

```bash
docker build -t titanic-app .
docker run -p 5000:5000 titanic-app
```

To deploy on [Render](https://render.com):

1. Create a new **Web Service** and connect this GitHub repository.
2. Choose the **Docker** runtime and the **Free** plan.
3. Render builds the image from the `Dockerfile` in the repository root.
4. The app reads its port from the `PORT` environment variable, which Render provides automatically.

> Note: train the model first (`python train.py`) so that `artifacts/model.pkl` is available to the deployed app.

## 📈 Results

Results are **pending a verified training run**. Once `train.py` and `evaluate.py` have been run against `data/Titanic-Dataset.csv`, this section will report the cross-validated accuracy of each model and the test-set accuracy, precision, recall, F1 score, ROC-AUC and confusion matrix of the selected model. No performance figures are claimed until that run is complete.

## 👤 Author

**Arfin Mahmud**

- GitHub: [github.com/arfinmahmudshiblu](https://github.com/arfinmahmudshiblu)
- LinkedIn: [linkedin.com/in/arfin-mahmud-data](https://www.linkedin.com/in/arfin-mahmud-data/)
