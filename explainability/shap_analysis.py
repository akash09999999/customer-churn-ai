import shap
import joblib
import pandas as pd

model = joblib.load("../models/churn_model.pkl")

data = pd.read_csv("../data/churn.csv")

X = data.drop(["customerID","Churn"], axis=1)

explainer = shap.Explainer(model)

shap_values = explainer(X)

shap.plots.bar(shap_values)