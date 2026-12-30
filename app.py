from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="CreditWise | Loan Approval Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Fintech Styling
st.markdown("""
<style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }
    .hero-title { font-size: 2rem; font-weight: 800; margin: 0; }
    .hero-sub { font-size: 0.95rem; opacity: 0.88; margin-top: 0.35rem; }
    .kpi-card {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .status-approved {
        background: linear-gradient(135deg, #065f46, #047857);
        padding: 1rem 1.4rem;
        border-radius: 12px;
        color: white;
        font-size: 1.2rem;
        font-weight: 700;
        text-align: center;
    }
    .status-rejected {
        background: linear-gradient(135deg, #7f1d1d, #b91c1c);
        padding: 1rem 1.4rem;
        border-radius: 12px;
        color: white;
        font-size: 1.2rem;
        font-weight: 700;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

BUNDLE_PATH = Path(__file__).resolve().parent / "loan_bundle.pkl"

@st.cache_resource
def load_bundle():
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)

bundle = load_bundle()
model = bundle["model"]
scaler = bundle.get("scaler")
columns = bundle.get("columns", [])

# Hero Banner
st.markdown("""
<div class="hero-card">
    <p class="hero-title">🏦 CreditWise Loan Approval Predictor</p>
    <p class="hero-sub">SecureTrust Bank • AI-Powered Credit Risk & Approval Dashboard (Gaussian Naive Bayes)</p>
</div>
""", unsafe_allow_html=True)

# Sidebar Inputs
st.sidebar.header("📝 Applicant Details")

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

b1, b2 = st.sidebar.columns(2)
with b1:
    if st.button("Strong Profile", use_container_width=True):
        st.session_state.update({
            "applicant_income": 12000.0, "coapplicant_income": 4000.0,
            "loan_amount": 15000.0, "credit_score": 780.0,
            "savings": 35000.0, "collateral_value": 25000.0,
            "dti_ratio": 0.15, "age": 32.0, "existing_loans": 1.0, "credit_history": 1.0,
        })
with b2:
    if st.button("High-Risk", use_container_width=True):
        st.session_state.update({
            "applicant_income": 1800.0, "coapplicant_income": 0.0,
            "loan_amount": 60000.0, "credit_score": 480.0,
            "savings": 500.0, "collateral_value": 0.0,
            "dti_ratio": 0.75, "age": 21.0, "existing_loans": 6.0, "credit_history": 0.0,
        })

for k, v in defaults.items():
    st.session_state.setdefault(k, v)

applicant_income = st.sidebar.number_input("Applicant Income (₹)", min_value=0.0, step=500.0, key="applicant_income")
coapplicant_income = st.sidebar.number_input("Coapplicant Income (₹)", min_value=0.0, step=500.0, key="coapplicant_income")
loan_amount = st.sidebar.number_input("Loan Amount (₹)", min_value=0.0, step=1000.0, key="loan_amount")
credit_score = st.sidebar.slider("Credit Score", 300, 900, int(st.session_state["credit_score"]), key="credit_score_slider")
savings = st.sidebar.number_input("Savings Balance (₹)", min_value=0.0, step=1000.0, key="savings")
collateral_value = st.sidebar.number_input("Collateral Value (₹)", min_value=0.0, step=1000.0, key="collateral_value")
dti_ratio = st.sidebar.slider("DTI Ratio", 0.0, 1.0, float(st.session_state["dti_ratio"]), 0.05, key="dti_slider")
age = st.sidebar.slider("Age (Years)", 18, 80, int(st.session_state["age"]), key="age_slider")
existing_loans = st.sidebar.number_input("Existing Loans", min_value=0.0, max_value=15.0, step=1.0, key="existing_loans")
credit_history = st.sidebar.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Good (1.0)" if x == 1.0 else "Poor (0.0)")
education = st.sidebar.selectbox("Education Level", ["Graduate", "Not Graduate"])
property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
loan_purpose = st.sidebar.selectbox("Loan Purpose", ["Home", "Personal", "Education", "Business"])

def build_input():
    if columns:
        base_vals = (
            list(scaler.mean_)
            if (scaler is not None and hasattr(scaler, "mean_") and len(scaler.mean_) == len(columns))
            else [0.0] * len(columns)
        )
        row = {col: float(val) for col, val in zip(columns, base_vals)}
        for k, v in {
            "Applicant_Income": applicant_income, "Coapplicant_Income": coapplicant_income,
            "Loan_Amount": loan_amount, "Credit_Score": credit_score,
            "Savings": savings, "Collateral_Value": collateral_value,
            "DTI_Ratio": dti_ratio, "Age": age,
            "Existing_Loans": existing_loans, "Credit_History": credit_history,
        }.items():
            if k in row:
                row[k] = float(v)
        for prefix, selected in [
            ("Education_Level_", education),
            ("Property_Area_", property_area),
            ("Loan_Purpose_", loan_purpose),
        ]:
            pcols = [c for c in columns if c.startswith(prefix)]
            if pcols:
                for c in pcols:
                    row[c] = 0.0
                if f"{prefix}{selected}" in row:
                    row[f"{prefix}{selected}"] = 1.0
        df_in = pd.DataFrame([row])[columns]
        return scaler.transform(df_in) if scaler is not None else df_in.to_numpy(dtype=float)
    n_feat = getattr(model, "n_features_in_", 27)
    return np.zeros((1, n_feat), dtype=float)

# Top KPI Cards
total_income = applicant_income + coapplicant_income
monthly_rate = 0.10 / 12
months = 36
est_emi = (loan_amount * monthly_rate * (1 + monthly_rate) ** months) / ((1 + monthly_rate) ** months - 1) if loan_amount > 0 else 0
coverage = ((savings + collateral_value) / loan_amount * 100) if loan_amount > 0 else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Monthly Income", f"₹{total_income:,.0f}")
k2.metric("Credit Score", f"{credit_score}", delta="Healthy" if credit_score >= 700 else "Below 700")
k3.metric("Est. EMI (36m @10%)", f"₹{est_emi:,.0f}/mo")
k4.metric("Asset Coverage", f"{coverage:.0f}%")

tab1, tab2, tab3 = st.tabs(["📊 Prediction Dashboard", "📈 Applicant Visuals", "ℹ️ About Project"])

with tab1:
    X = build_input()
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else [1 - pred, pred]
    approval_pct = proba[1] * 100

    c_left, c_right = st.columns([1.1, 1])
    with c_left:
        if pred == 1:
            st.markdown(f'<div class="status-approved">✅ Loan Approved — {approval_pct:.1f}% Confidence</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-rejected">❌ Loan Rejected — {proba[0]*100:.1f}% Risk</div>', unsafe_allow_html=True)

        st.write("")
        st.subheader("Decision Drivers")
        st.progress(min(max(credit_score / 900, 0.0), 1.0), text=f"Credit Score Strength: {credit_score}/900")
        st.progress(min(max(1 - dti_ratio, 0.0), 1.0), text=f"Debt-to-Income Safety: {(1 - dti_ratio)*100:.0f}%")
        st.progress(min(max(coverage / 150, 0.0), 1.0), text=f"Savings + Collateral Backing: {coverage:.0f}%")

    with c_right:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=approval_pct,
            number={"suffix": "%"},
            title={"text": "Approval Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#10b981" if pred == 1 else "#ef4444"},
                "steps": [
                    {"range": [0, 40], "color": "rgba(239,68,68,0.25)"},
                    {"range": [40, 70], "color": "rgba(245,158,11,0.25)"},
                    {"range": [70, 100], "color": "rgba(16,185,129,0.25)"},
                ],
            },
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True)

with tab2:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_bar = go.Figure(data=[
            go.Bar(name="Applicant", x=["Income", "Savings", "Collateral", "Loan Req."], y=[total_income, savings, collateral_value, loan_amount], marker_color="#3b82f6"),
            go.Bar(name="Safe Benchmark", x=["Income", "Savings", "Collateral", "Loan Req."], y=[12000, 20000, 15000, 25000], marker_color="#10b981"),
        ])
        fig_bar.update_layout(barmode="group", title="Financial Profile vs Safe Benchmark (₹)", height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_g2:
        fig_pie = go.Figure(data=[go.Pie(
            labels=["Approval Prob.", "Rejection Prob."],
            values=[proba[1] * 100, proba[0] * 100],
            hole=0.55,
            marker_colors=["#10b981", "#ef4444"],
        )])
        fig_pie.update_layout(title="Probability Split", height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pie, use_container_width=True)

with tab3:
    st.markdown("""
    ### CreditWise Loan Approval System (Minor Project I — CD-508)
    * **Organization Scenario:** SecureTrust Bank
    * **Model:** Gaussian Naive Bayes trained on 27 scaled features (`credit_wise.ipynb`)
    * **Department:** CSE-DS, BGIEM Jabalpur
    * **Team:** Himanshu Shekhar, Esha Gupta, Taishq Yadav, Pushpraj Singh Rajput
    """)