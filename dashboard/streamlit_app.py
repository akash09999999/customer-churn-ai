import streamlit as st
import joblib
import numpy as np

model = joblib.load("../models/churn_model.pkl")

st.title("Customer Churn Prediction")

tenure = st.slider("Tenure",0,72)
monthly = st.number_input("Monthly Charges")
total = st.number_input("Total Charges")

if st.button("Predict"):

    features = np.array([[tenure,monthly,total]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("Customer Likely To Churn")
    else:
        st.success("Customer Will Stay")