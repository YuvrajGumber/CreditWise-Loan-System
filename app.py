import streamlit as st
import pandas as pd
import pickle


# -----------------------------
# Load trained model
# -----------------------------
with open("nb_model.pkl", "rb") as f:
    nb_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("ohe.pkl", "rb") as f:
    ohe = pickle.load(f)


# -----------------------------
# Streamlit page
# -----------------------------
st.set_page_config(
    page_title="CreditWise Loan System",
    page_icon="💰",
    layout="wide"
)

st.title("💰 CreditWise Loan Approval System")
st.write("Enter the applicant details below to predict loan approval.")


# -----------------------------
# Input fields
# -----------------------------
col1, col2 = st.columns(2)

with col1:

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0.0,
        value=15000.0
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=0.0,
        value=8000.0
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    dependents = st.number_input(
        "Dependents",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300.0,
        max_value=900.0,
        value=750.0
    )

    existing_loans = st.number_input(
        "Existing Loans",
        min_value=0,
        max_value=20,
        value=0,
        step=1
    )

    dti_ratio = st.number_input(
        "DTI Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.01
    )

    savings = st.number_input(
        "Savings",
        min_value=0.0,
        value=30000.0
    )

    collateral_value = st.number_input(
        "Collateral Value",
        min_value=0.0,
        value=50000.0
    )


with col2:

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0.0,
        value=10000.0
    )

    loan_term = st.number_input(
        "Loan Term (months)",
        min_value=1,
        max_value=120,
        value=36,
        step=1
    )

    education_level = st.selectbox(
        "Education Level",
        ["Graduate", "Not Graduate"]
    )

    employment_status = st.selectbox(
        "Employment Status",
        ["Salaried", "Self-employed", "Unemployed"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Married", "Single"]
    )

    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Business", "Car", "Education", "Home", "Personal"]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Rural", "Semiurban", "Urban"]
    )

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    employer_category = st.selectbox(
        "Employer Category",
        ["Government", "MNC", "Private", "Unemployed"]
    )


# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Check Loan Approval"):

    # Education_Level was LabelEncoded
    education_encoded = 0 if education_level == "Graduate" else 1


    # -----------------------------
    # Categorical features
    # -----------------------------
    categorical_data = pd.DataFrame({
        "Employment_Status": [employment_status],
        "Marital_Status": [marital_status],
        "Loan_Purpose": [loan_purpose],
        "Property_Area": [property_area],
        "Gender": [gender],
        "Employer_Category": [employer_category]
    })

    encoded = ohe.transform(categorical_data)

    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(categorical_data.columns)
    )


    # -----------------------------
    # Numerical features
    # -----------------------------
    numerical_data = pd.DataFrame({
        "Applicant_Income": [applicant_income],
        "Coapplicant_Income": [coapplicant_income],
        "Age": [age],
        "Dependents": [dependents],
        "Credit_Score": [credit_score],
        "Existing_Loans": [existing_loans],
        "DTI_Ratio": [dti_ratio],
        "Savings": [savings],
        "Collateral_Value": [collateral_value],
        "Loan_Amount": [loan_amount],
        "Loan_Term": [loan_term],
        "Education_Level": [education_encoded]
    })


    # -----------------------------
    # Feature engineering
    # -----------------------------
    numerical_data["DTI_Ratio_sq"] = dti_ratio ** 2
    numerical_data["Credit_Score_sq"] = credit_score ** 2


    # IMPORTANT:
    # Final notebook model drops original
    # Credit_Score and DTI_Ratio
    numerical_data = numerical_data.drop(
        columns=["Credit_Score", "DTI_Ratio"]
    )


    # -----------------------------
    # Combine data
    # -----------------------------
    input_data = pd.concat(
        [numerical_data, encoded_df],
        axis=1
    )


    # -----------------------------
    # Final feature order
    # -----------------------------
    feature_columns = [
        "Applicant_Income",
        "Coapplicant_Income",
        "Age",
        "Dependents",
        "Existing_Loans",
        "Savings",
        "Collateral_Value",
        "Loan_Amount",
        "Loan_Term",
        "Education_Level"
    ]

    feature_columns += list(
        ohe.get_feature_names_out(categorical_data.columns)
    )

    feature_columns += [
        "DTI_Ratio_sq",
        "Credit_Score_sq"
    ]


    input_data = input_data[feature_columns]


    # -----------------------------
    # Scale
    # -----------------------------
    input_scaled = scaler.transform(input_data)


    # -----------------------------
    # Prediction
    # -----------------------------
    prediction = nb_model.predict(input_scaled)[0]


    # -----------------------------
    # Result
    # -----------------------------
    if prediction == 1:
        st.success("✅ Loan Approved!")
    else:
        st.error("❌ Loan Not Approved.")