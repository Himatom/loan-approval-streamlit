from pathlib import Path
import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Loan Approval Prediction")
st.caption("CreditWise • SecureTrust Bank ML System (Gaussian Naive Bayes)")

BUNDLE_PATH = Path(__file__).resolve().parent / "loan_bundle.pkl"

@st.cache_resource
def load_bundle():
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)

bundle = load_bundle()
model = bundle["model"]
demo_samples = bundle.get("demo_samples", {})

if demo_samples:
    choice = st.selectbox("Select Verified Test Applicant (Scaled Features)", list(demo_samples.keys()))
    X = np.array(demo_samples[choice], dtype=float).reshape(1, -1)
else:
    st.warning("demo_samples not found in loan_bundle.pkl; using zero vector.")
    n_feat = getattr(model, "n_features_in_", 27)
    X = np.zeros((1, n_feat), dtype=float)

if st.button("Predict Loan Approval", type="primary", use_container_width=True):
    pred = int(model.predict(X)[0])
    if pred == 1:
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Rejected ❌")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        st.info(f"Approval Probability: **{proba[1]*100:.1f}%** | Rejection Probability: **{proba[0]*100:.1f}%**")