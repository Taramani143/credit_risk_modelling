import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_xgboost_model.pkl")
encoders = {
    "Sex": joblib.load("le_Sex.pkl"),
    "Housing": joblib.load("le_Housing.pkl"),
    "Saving_accounts": joblib.load("le_Saving accounts.pkl"),
    "Checking_account": joblib.load("le_Checking account.pkl")
}


st.title("Credit Risk Prediction app")
st.write(" Enter applicant information to predict if the credit is good or bad.")

age = st.number_input("Age", min_value=18, max_value=80, value=30)
sex = st.selectbox("Sex", options=["male", "female"])
job = st.number_input("Job", min_value=0, max_value=3, value=1)
housing = st.selectbox("Housing", options=["own", "rent", "free"])
saving_accounts = st.selectbox("Saving Accounts", options=["little","moderate", "quite rich", "rich"])
checking_account = st.selectbox("Checking Account", options=["little", "moderate", "rich"])
credit_amount = st.number_input("Credit Amount", min_value=0, value=1000)
duration = st.number_input("Duration (in months)", min_value=1, value=12)

input_df = pd.DataFrame({
    "Age": [age],
    "Sex": [encoders["Sex"].transform([sex])[0]],
    "Job": [job],
    "Housing": [encoders["Housing"].transform([housing])[0]],
    "Saving accounts": [encoders["Saving_accounts"].transform([saving_accounts])[0]],  
    "Checking account": [encoders["Checking_account"].transform([checking_account])[0]],  
    "Credit amount": [credit_amount],  
    "Duration": [duration]
})


if st.button("Predict Risk"):
    pred = model.predict(input_df)[0]

    if pred == 1:
        st.success("The  predicted credit risk is good.")
    else:
        st.error("The  predicted credit risk is bad.")
