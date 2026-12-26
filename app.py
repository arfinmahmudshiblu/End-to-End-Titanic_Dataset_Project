"""Flask web app for Titanic survival prediction."""
import os

import pandas as pd
from flask import Flask, render_template_string, request

from dataset import FEATURES, add_features, load_config
from model import load_model

app = Flask(__name__)
config = load_config()
try:
    model = load_model(config["model_path"])
except Exception:
    model = None

PAGE = """
<!doctype html><title>Titanic Survival Prediction</title>
<h1>Titanic Survival Prediction</h1>
<form method="post">
<label>Name <input name="Name" value="Braund, Mr. Owen Harris" required></label><br>
<label>Class <select name="Pclass"><option>1</option><option>2</option><option selected>3</option></select></label><br>
<label>Sex <select name="Sex"><option>male</option><option>female</option></select></label><br>
<label>Age <input name="Age" type="number" step="any" value="22" required></label><br>
<label>Siblings/spouses <input name="SibSp" type="number" value="1" required></label><br>
<label>Parents/children <input name="Parch" type="number" value="0" required></label><br>
<label>Fare <input name="Fare" type="number" step="any" value="7.25" required></label><br>
<label>Embarked <select name="Embarked"><option>S</option><option>C</option><option>Q</option></select></label><br>
<button type="submit">Predict</button></form>
{% if result %}<p>{{ result }}</p>{% endif %}
"""


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if model is None:
            result = "Model not trained yet. Run train.py to create artifacts/model.pkl."
        else:
            row = {"Name": request.form["Name"], "Pclass": int(request.form["Pclass"]), "Sex": request.form["Sex"], "Age": float(request.form["Age"]), "SibSp": int(request.form["SibSp"]), "Parch": int(request.form["Parch"]), "Fare": float(request.form["Fare"]), "Embarked": request.form["Embarked"]}
            features = add_features(pd.DataFrame([row]))[FEATURES]
            probability = model.predict_proba(features)[0, 1]
            outcome = "likely to survive" if probability >= 0.5 else "unlikely to survive"
            result = f"Survival probability: {probability:.1%} - {outcome}."
    return render_template_string(PAGE, result=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
