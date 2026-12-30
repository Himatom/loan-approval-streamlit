from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Loan Approval Prediction")

BUNDLE_PATH = Path(__file__).resolve().parent / "loan_bundle.pkl"

@st.cache_resource
def load_bundle():
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)

bundle = load_bundle()
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]

# Basic UI inputs — apne dataset ke hisaab se labels/values adjust kar sakte ho
applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0)
loan_amount = st.number_input("Loan Amount", min_value=0.0, value=150.0)
credit_history = st.selectbox("Credit History", [1.0, 0.0])

if st.button("Predict"):
    # Pehle saare columns 0 se fill karke exact training order banao
    row = {col: float(scaler.mean_[i]) for i, col in enumerate(columns)}

    for key, val in [
        ("Applicant_Income", applicant_income),
        ("ApplicantIncome", applicant_income),
        ("Coapplicant_Income", coapplicant_income),
        ("CoapplicantIncome", coapplicant_income),
        ("Loan_Amount", loan_amount),
        ("LoanAmount", loan_amount),
        ("Credit_History", credit_history),
    ]:
        if key in row:
            row[key] = float(val)

    df_input = pd.DataFrame([row])[columns]
    X_scaled = scaler.transform(df_input)
    pred = model.predict(X_scaled)[0]

    if int(pred) == 1:
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Rejected ❌")