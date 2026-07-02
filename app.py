import streamlit as st
import pickle
import numpy as np

# Load the trained Ridge Regression model
with open("ridge_model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="Energy Efficiency Prediction", page_icon="🏠")

st.title("🏠 Energy Efficiency Prediction")
st.write("Predict the Heating Load of a Building using Ridge Regression")

# User Inputs
relative_compactness = st.number_input("Relative Compactness", value=0.98)
surface_area = st.number_input("Surface Area", value=514.50)
wall_area = st.number_input("Wall Area", value=294.00)
roof_area = st.number_input("Roof Area", value=110.25)
overall_height = st.number_input("Overall Height", value=7.0)
orientation = st.selectbox("Orientation", [2, 3, 4, 5])
glazing_area = st.selectbox("Glazing Area", [0.0, 0.10, 0.25, 0.40])
glazing_area_distribution = st.selectbox(
    "Glazing Area Distribution",
    [0, 1, 2, 3, 4, 5]
)

# Prediction Button
if st.button("Predict Heating Load"):

    features = np.array([[relative_compactness,
                          surface_area,
                          wall_area,
                          roof_area,
                          overall_height,
                          orientation,
                          glazing_area,
                          glazing_area_distribution]])

    prediction = model.predict(features)

    st.success(f"Predicted Heating Load: {prediction[0]:.2f}")
