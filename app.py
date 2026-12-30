from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Loan Approval Prediction")
st.caption("CreditWise • SecureTrust Bank ML System (Manual Input)")

BUNDLE_PATH = Path(__file__).resolve().parent / "loan_bundle.pkl"

@st.cache_resource
def load_bundle():
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)

bundle = load_bundle()
model = bundle["model"]
scaler = bundle.get("scaler")
columns = bundle.get("columns", [])

# Default manual values (pehle wale approved applicant ke aas-paas)
defaults = {
    "applicant_income": 7390.0,
    "coapplicant_income": 2106.0,
    "loan_amount": 27943.0,
    "credit_score": 674.0,
    "savings": 13844.0,
    "collateral_value": 6908.0,
    "dti_ratio": 0.20,
    "age": 25.0,
    "existing_loans": 4.0,
    "credit_history": 1.0,
}

# Optional quick-fill buttons (form values ko edit bhi kar sakte ho)
b1, b2 = st.columns(2)
with b1:
    if st.button("Fill Strong Applicant", use_container_width=True):
        st.session_state.update({
            "applicant_income": 12000.0,
            "coapplicant_income": 4000.0,
            "loan_amount": 15000.0,
            "credit_score": 780.0,
            "savings": 35000.0,
            "collateral_value": 25000.0,
            "dti_ratio": 0.15,
            "age": 32.0,
            "existing_loans": 1.0,
            "credit_history": 1.0,
        })
with b2:
    if st.button("Fill High-Risk Applicant", use_container_width=True):
        st.session_state.update({
            "applicant_income": 1800.0,
            "coapplicant_income": 0.0,
            "loan_amount": 60000.0,
            "credit_score": 480.0,
            "savings": 500.0,
            "collateral_value": 0.0,
            "dti_ratio": 0.75,
            "age": 21.0,
            "existing_loans": 6.0,
            "credit_history": 0.0,
        })

for k, v in defaults.items():
    st.session_state.setdefault(k, v)

col1, col2 = st.columns(2)
with col1:
    applicant_income = st.number_input("Applicant Income", min_value=0.0, step=500.0, key="applicant_income")
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, step=500.0, key="coapplicant_income")
    loan_amount = st.number_input("Loan Amount", min_value=0.0, step=1000.0, key="loan_amount")
    credit_score = st.number_input("Credit Score", min_value=300.0, max_value=900.0, step=10.0, key="credit_score")
    credit_history = st.selectbox("Credit History", options=[1.0, 0.0], index=0 if st.session_state["credit_history"] == 1.0 else 1)

with col2:
    savings = st.number_input("Savings", min_value=0.0, step=1000.0, key="savings")
    collateral_value = st.number_input("Collateral Value", min_value=0.0, step=1000.0, key="collateral_value")
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=2.0, step=0.05, key="dti_ratio")
    age = st.number_input("Age", min_value=18.0, max_value=85.0, step=1.0, key="age")
    existing_loans = st.number_input("Existing Loans", min_value=0.0, max_value=15.0, step=1.0, key="existing_loans")

# Optional categorical toggles (agar one-hot columns columns list mein hon toh match honge)
education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
loan_purpose = st.selectbox("Loan Purpose", ["Home", "Personal", "Education", "Business"])

def build_feature_dataframe():
    if columns:
        base_vals = (
            list(scaler.mean_)
            if (scaler is not None and hasattr(scaler, "mean_") and len(scaler.mean_) == len(columns))
            else [0.0] * len(columns)
        )
        row = {col: float(val) for col, val in zip(columns, base_vals)}

        direct_map = {
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": coapplicant_income,
            "Loan_Amount": loan_amount,
            "Credit_Score": credit_score,
            "Savings": savings,
            "Collateral_Value": collateral_value,
            "DTI_Ratio": dti_ratio,
            "Age": age,
            "Existing_Loans": existing_loans,
            "Credit_History": credit_history,
        }
        for col_name, val in direct_map.items():
            if col_name in row:
                row[col_name] = float(val)

        # One-hot columns reset karke selected category ko 1.0 set karo
        for prefix, selected in [
            ("Education_Level_", education),
            ("Property_Area_", property_area),
            ("Loan_Purpose_", loan_purpose),
        ]:
            prefix_cols = [c for c in columns if c.startswith(prefix)]
            if prefix_cols:
                for c in prefix_cols:
                    row[c] = 0.0
                target = f"{prefix}{selected}"
                if target in row:
                    row[target] = 1.0

        df_in = pd.DataFrame([row])[columns]
        if scaler is not None:
            return scaler.transform(df_in)
        return df_in.to_numpy(dtype=float)

    n_feat = getattr(model, "n_features_in_", 10)
    arr = np.array([[
        applicant_income, coapplicant_income, loan_amount, credit_score,
        savings, collateral_value, dti_ratio, age, existing_loans, credit_history
    ]], dtype=float)
    if arr.shape[1] < n_feat:
        arr = np.pad(arr, ((0, 0), (0, n_feat - arr.shape[1])))
    return arr[:, :n_feat]

if st.button("Predict Loan Approval", type="primary", use_container_width=True):
    X = build_feature_dataframe()
    pred = int(model.predict(X)[0])

    if pred == 1:
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Rejected ❌")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        st.info(f"Approval Probability: **{proba[1]*100:.1f}%** | Rejection Probability: **{proba[0]*100:.1f}%**")