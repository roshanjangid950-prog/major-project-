import streamlit as st
import numpy as np
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💰",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.stApp {
    background-color: #f4f6f9;
}

.main-box {
    background: white;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}

.stButton>button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    background-color: #2563eb;
    color: white;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #1d4ed8;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<h1 style='text-align:center; color:#2563eb;'>
💰 Loan Approval Predictor
</h1>

<p style='text-align:center;'>
Enter applicant details below
</p>
""", unsafe_allow_html=True)

# ---------------- MAIN BOX ----------------
st.markdown('<div class="main-box">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

# ---------------- INPUTS ----------------
with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    dependents = st.selectbox(
        "Dependents",
        [0, 1, 2, 3]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

with col2:

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0
    )

    loan_amount_term = st.number_input(
        "Loan Amount Term",
        min_value=0
    )

    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0]
    )

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- CONVERT DATA ----------------
gender = 1 if gender == "Male" else 0

education = 1 if education == "Graduate" else 0

self_employed = 1 if self_employed == "Yes" else 0

# ---------------- FEATURE ARRAY ----------------
features = np.array([[
    gender,
    dependents,
    education,
    self_employed,
    applicant_income,
    loan_amount,
    loan_amount_term,
    credit_history
]])

# ---------------- PREDICTION ----------------
if st.button("Predict Loan Status"):

    # Scale input data
    features_scaled = scaler.transform(features)

    # Prediction
    prediction = model.predict(features_scaled)

    st.markdown("---")

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
        st.balloons()

    else:
        st.error("❌ Loan Rejected")

# ---------------- FOOTER ----------------
st.markdown("""
<br>
<p style='text-align:center; color:gray;'>
Made with ❤️ using Streamlit
</p>
""", unsafe_allow_html=True)