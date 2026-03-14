import shap
import joblib
from preprocess import preprocess_data

# Load processed dataset
X, y = preprocess_data("data/churn.csv")

# Load trained model
model = joblib.load("models/churn_model.pkl")

# Create SHAP explainer
explainer = shap.Explainer(model)

# Calculate SHAP values
shap_values = explainer(X)

# Plot feature importance
shap.plots.bar(shap_values)