from pathlib import Path
import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Loan Approval Prediction")

MODEL_PATH = Path(__file__).resolve().parent / "loan_approval_model.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()
n_features = getattr(model, "n_features_in_", None)

st.success("Model load ho gaya!")
if n_features:
    st.caption(f"Model ko {n_features} scaled numbers chahiye.")

raw_values = st.text_input("Comma se alag numbers daalo (test ke liye)", value="")

if st.button("Predict"):
    try:
        vals = [float(x.strip()) for x in raw_values.split(",") if x.strip() != ""]
        X = np.array(vals, dtype=float).reshape(1, -1)
        pred = model.predict(X)[0]
        st.success(f"Prediction: {pred}")
    except Exception as e:
        st.error(f"Error: {e}")