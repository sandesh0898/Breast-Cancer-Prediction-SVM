
import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="centered"
)

st.title("🎗️ Breast Cancer Classification")
st.write("Machine Learning Project using Support Vector Machine (SVM)")

st.warning(
    "Educational demonstration only. "
    "This application is not a medical diagnostic tool."
)

st.subheader("Enter Sample Measurements")

feature_names = [
    "radius_mean", "texture_mean", "perimeter_mean",
    "area_mean", "smoothness_mean", "compactness_mean",
    "concavity_mean", "concave_points_mean", "symmetry_mean",
    "fractal_dimension_mean", "radius_se", "texture_se",
    "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se",
    "symmetry_se", "fractal_dimension_se", "radius_worst",
    "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst",
    "fractal_dimension_worst"
]

values = []

for feature in feature_names:
    value = st.number_input(
        feature.replace("_", " ").title(),
        min_value=0.0,
        value=0.0,
        format="%.4f"
    )
    values.append(value)

if st.button("Classify Sample"):
    sample = pd.DataFrame([values], columns=feature_names)

    scaled_sample = scaler.transform(sample)
    prediction = model.predict(scaled_sample)[0]

    st.subheader("Classification Result")

    if prediction == 1:
        st.success("Model classification: Malignant")
    else:
        st.info("Model classification: Benign")

    st.caption(
        "This is a model demonstration using manually entered values, "
        "not a clinical assessment."
    )
