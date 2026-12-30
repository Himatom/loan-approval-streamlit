from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Loan Approval Prediction")
st.caption("CreditWise • SecureTrust Bank ML System")

BUNDLE_PATH = Path(__file__).resolve().parent / "loan_bundle.pkl"

@st.cache_resource
def load_bundle():
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)

bundle = load_bundle()
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]

col1, col2 = st.columns(2)

with col1:
    applicant_income = st.number_input("Applicant Income", min_value=0.0, value=7390.0, step=500.0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=2106.0, step=500.0)
    loan_amount = st.number_input("Loan Amount", min_value=0.0, value=27943.0, step=1000.0)
    credit_score = st.number_input("Credit Score", min_value=300.0, max_value=900.0, value=674.0, step=10.0)

with col2:
    savings = st.number_input("Savings", min_value=0.0, value=13844.0, step=1000.0)
    collateral_value = st.number_input("Collateral Value", min_value=0.0, value=6908.0, step=1000.0)
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=1.0, value=0.20, step=0.05)
    age = st.number_input("Age", min_value=18.0, max_value=80.0, value=25.0, step=1.0)
    existing_loans = st.number_input("Existing Loans", min_value=0.0, max_value=10.0, value=4.0, step=1.0)

if st.button("Predict Loan Approval", type="primary", use_container_width=True):
    # Baki columns ko 0 ki jagah scaler ki average (mean) value se fill karo
    row = {col: float(scaler.mean_[i]) for i, col in enumerate(columns)}

    for key, val in [
        ("Applicant_Income", applicant_income),
        ("Coapplicant_Income", coapplicant_income),
        ("Loan_Amount", loan_amount),
        ("Credit_Score", credit_score),
        ("Savings", savings),
        ("Collateral_Value", collateral_value),
        ("DTI_Ratio", dti_ratio),
        ("Age", age),
        ("Existing_Loans", existing_loans),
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

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]
        st.info(f"Approval Probability: **{proba[1]*100:.1f}%** | Rejection Probability: **{proba[0]*100:.1f}%**")