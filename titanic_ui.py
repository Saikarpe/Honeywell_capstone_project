import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained model
pipe_2 = joblib.load('titanic_model.pkl')

st.title("Titanic Survival Prediction")

st.write("Enter passenger details to predict survival:")

# Input fields (reduced features)
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
fare = st.number_input("Fare", min_value=0.0, value=7.25)

# Default values for reduced features
sibsp = 0
parch = 0
embarked = 'S'  # Most common

# Preprocess input
sex_num = 1 if sex == "male" else 0
embarked_s = 1 if embarked == "S" else 0
embarked_q = 1 if embarked == "Q" else 0
embarked_c = 1 if embarked == "C" else 0

input_data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex_num],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch': [parch],
    'Fare': [fare],
    'Embarked_S': [embarked_s],
    'Embarked_Q': [embarked_q],
    'Embarked_C': [embarked_c]
})

st.write("Input Data (SibSp and Parch set to 0, Embarked set to S):")
st.dataframe(input_data)

if st.button("Predict Survival"):
    prediction = pipe_2.predict(input_data)[0]
    st.write(f"Predicted Survival: {'Yes' if prediction == 1 else 'No'}")