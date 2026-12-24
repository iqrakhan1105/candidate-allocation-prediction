
import streamlit as st
import pandas as pd
import joblib
from catboost import CatBoostClassifier

# Load CatBoost model
cat_model = CatBoostClassifier()
cat_model.load_model("catboost_model.cbm")

# Load Tuned KNN model
knn_model = joblib.load("tuned_knn_model.pkl")

# Website heading
st.title("Candidate Allocation Prediction")

st.write("Choose a Machine Learning model and enter candidate scores.")

# Model selection
model_choice = st.selectbox(
    "Select Machine Learning Model",
    ["CatBoost", "Tuned KNN"]
)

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

    # Select model
    if model_choice == "CatBoost":
        prediction = cat_model.predict(input_data)
    else:
        prediction = knn_model.predict(input_data)

    result = prediction.reshape(-1)[0]

    st.success("Predicted Allocation Status: " + str(result))
