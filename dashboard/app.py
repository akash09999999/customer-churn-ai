import streamlit as st
import pandas as pd
import joblib
import sys
import os

sys.path.append(os.path.abspath("src"))

from preprocess import preprocess_data
st.title("📊 AI Customer Churn Prediction System")

model = joblib.load("models/churn_model.pkl")

df = pd.read_csv("data/churn.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Churn Distribution")
st.bar_chart(df["Churn"].value_counts())


st.sidebar.header("Customer Data")

# Create empty dictionary
input_data = {}

for column in df.columns:

    if column == "customerID" or column == "Churn":
        continue

    if df[column].dtype == "object":
        input_data[column] = st.sidebar.selectbox(column, df[column].unique())
    else:
        input_data[column] = st.sidebar.number_input(column, float(df[column].mean()))

if st.sidebar.button("Predict"):

    prediction = model.predict(new_customer)

    probability = model.predict_proba(new_customer)

    churn_prob = probability[0][1] * 100

    st.write("Churn Probability:", round(churn_prob,2), "%")

    if prediction[0] == 1:
        st.error("⚠ Customer Likely To Churn")
    else:
        st.success("✅ Customer Will Stay")

    # Feature importance chart
    st.subheader("Feature Importance")

    import matplotlib.pyplot as plt

    importances = model.feature_importances_

    feature_names = X.columns

    fig, ax = plt.subplots()

    ax.barh(feature_names, importances)

    ax.set_title("Factors Influencing Customer Churn")

    st.pyplot(fig)
