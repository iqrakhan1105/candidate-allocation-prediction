
import streamlit as st
import pandas as pd
from catboost import CatBoostClassifier

# Load the trained Machine Learning model
model = CatBoostClassifier()
model.load_model("catboost_model.cbm")

# Website heading
st.title("Candidate Allocation Prediction")

st.write("Enter candidate scores to predict the allocation status.")

# Input fields
candidate = st.number_input("Candidate ProSki", min_value=0.0)
generic = st.number_input("Generic ProSki", min_value=0.0)
job = st.number_input("Job Proski", min_value=0.0)

# Prediction button
if st.button("Predict Allocation Status"):

    input_data = pd.DataFrame({
        "Candidate ProSki": [candidate],
        "Generic ProSki": [generic],
        "Job Proski": [job]
    })

    prediction = model.predict(input_data)

    st.success("Predicted Allocation Status: " + str(prediction[0][0]))
