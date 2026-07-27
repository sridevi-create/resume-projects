import streamlit as st
import pickle
import pandas as pd

# -------------------------
# Load Model and Encoders
# -------------------------
model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")
st.markdown("### Predict whether a customer is likely to churn.")

st.divider()

# -------------------------
# Input Columns
# -------------------------
col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        encoders["gender"].classes_
    )

    senior = st.selectbox(
        "Senior Citizen",
        [0,1]
    )

    partner = st.selectbox(
        "Partner",
        encoders["Partner"].classes_
    )

    dependents = st.selectbox(
        "Dependents",
        encoders["Dependents"].classes_
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

    phone = st.selectbox(
        "Phone Service",
        encoders["PhoneService"].classes_
    )

    multiline = st.selectbox(
        "Multiple Lines",
        encoders["MultipleLines"].classes_
    )

    internet = st.selectbox(
        "Internet Service",
        encoders["InternetService"].classes_
    )

    security = st.selectbox(
        "Online Security",
        encoders["OnlineSecurity"].classes_
    )

    backup = st.selectbox(
        "Online Backup",
        encoders["OnlineBackup"].classes_
    )

with col2:

    protection = st.selectbox(
        "Device Protection",
        encoders["DeviceProtection"].classes_
    )

    support = st.selectbox(
        "Tech Support",
        encoders["TechSupport"].classes_
    )

    tv = st.selectbox(
        "Streaming TV",
        encoders["StreamingTV"].classes_
    )

    movies = st.selectbox(
        "Streaming Movies",
        encoders["StreamingMovies"].classes_
    )

    contract = st.selectbox(
        "Contract",
        encoders["Contract"].classes_
    )

    paper = st.selectbox(
        "Paperless Billing",
        encoders["PaperlessBilling"].classes_
    )

    payment = st.selectbox(
        "Payment Method",
        encoders["PaymentMethod"].classes_
    )

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=500.0
    )

# -------------------------
# Prediction
# -------------------------
if st.button("🔍 Predict Churn", use_container_width=True):

    data = pd.DataFrame({

        "gender":[encoders["gender"].transform([gender])[0]],

        "SeniorCitizen":[senior],

        "Partner":[encoders["Partner"].transform([partner])[0]],

        "Dependents":[encoders["Dependents"].transform([dependents])[0]],

        "tenure":[tenure],

        "PhoneService":[encoders["PhoneService"].transform([phone])[0]],

        "MultipleLines":[encoders["MultipleLines"].transform([multiline])[0]],

        "InternetService":[encoders["InternetService"].transform([internet])[0]],

        "OnlineSecurity":[encoders["OnlineSecurity"].transform([security])[0]],

        "OnlineBackup":[encoders["OnlineBackup"].transform([backup])[0]],

        "DeviceProtection":[encoders["DeviceProtection"].transform([protection])[0]],

        "TechSupport":[encoders["TechSupport"].transform([support])[0]],

        "StreamingTV":[encoders["StreamingTV"].transform([tv])[0]],

        "StreamingMovies":[encoders["StreamingMovies"].transform([movies])[0]],

        "Contract":[encoders["Contract"].transform([contract])[0]],

        "PaperlessBilling":[encoders["PaperlessBilling"].transform([paper])[0]],

        "PaymentMethod":[encoders["PaymentMethod"].transform([payment])[0]],

        "MonthlyCharges":[monthly],

        "TotalCharges":[total]

    })

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("⚠️ Customer is likely to CHURN")

        st.metric(
            "Churn Probability",
            f"{probability[1]*100:.2f}%"
        )

    else:

        st.success("✅ Customer is NOT likely to churn")

        st.metric(
            "Retention Probability",
            f"{probability[0]*100:.2f}%"
        )