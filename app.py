from pathlib import Path
import joblib
import streamlit as st
import pandas as pd

MODEL_PATH = Path("models/house_price_model.joblib")
st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction System")
st.write("Enter property details to estimate a house price using a Linear Regression model.")

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python train.py` first, then restart the app.")
    st.stop()

model = joblib.load(MODEL_PATH)
st.subheader("Property details")
c1, c2 = st.columns(2)
with c1:
    area = st.number_input("Area (sq. ft.)", min_value=300, max_value=10000, value=1200, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=8, value=2)
with c2:
    age = st.number_input("Property age (years)", min_value=0, max_value=100, value=5)
    location = st.slider("Location score (1 = lower, 10 = higher)", 1, 10, 7)
    parking = st.number_input("Parking spaces", min_value=0, max_value=5, value=1)

if st.button("Predict House Price", type="primary"):
    sample = pd.DataFrame([{
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "property_age_years": age, "location_score": location,
        "parking_spaces": parking
    }])
    prediction = float(model.predict(sample)[0])
    st.success(f"Estimated price: ₹{prediction:,.0f}")
    st.caption("Demo estimate only. Real prices depend on locality, market conditions, legal status, and many other factors.")
