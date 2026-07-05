import streamlit as st
import joblib
import numpy as np

# load model
model = joblib.load("model.pkl")

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)
st.title("🏠 House Price Predicton")

st.write("Enter house details below")

area = st.number_input(
    "Area (Square Feet)",
    min_value=500,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Bathrooms",
    min_value=1,
    max_value=10,
    value=3
)

stores = st.number_input(
    "Stores",
    min_value=1,
    max_value=5,
    value=1
)
parking = st.number_input(
    "Parking",
    min_value=1,
    max_value=5,
    value=1
)

if st.button("Predict Price"):
    
    Features = np.array([[area, bedrooms, bathrooms, stores, parking]])
    
    Prediction = model.predict(Features)
    
    st.success(f"Estimated House Price: ₹ {Prediction[0]:,.2f}")
