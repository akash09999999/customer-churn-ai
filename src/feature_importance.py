import joblib
import matplotlib.pyplot as plt
from preprocess import preprocess_data

X, y = preprocess_data("data/churn.csv")

model = joblib.load("models/churn_model.pkl")

importances = model.feature_importances_

plt.figure()
plt.bar(range(len(importances)), importances)
plt.title("Feature Importance for Customer Churn")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()