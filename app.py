from pathlib import Path
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.write("Enter the property details to estimate its price.")

MODEL_PATH = Path(__file__).resolve().parent / "house_price_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Upload house_price_model.pkl to the same GitHub folder as app.py."
        )
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as exc:
    st.error("Unable to load the prediction model.")
    st.info(str(exc))
    st.stop()

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (sq. ft.)", min_value=300, max_value=10000, value=1500, step=100)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=1)
with col2:
    age = st.number_input("Age of property (years)", min_value=0, max_value=100, value=5)
    location = st.selectbox("Location", ["Rural", "Suburban", "Urban"], index=2)
    parking = st.selectbox("Parking spaces", [0, 1, 2, 3], index=1)

if st.button("Predict house price", type="primary", use_container_width=True):
    location_code = {"Rural": 0, "Suburban": 1, "Urban": 2}[location]
    sample = pd.DataFrame([{
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "location_score": location_code, "parking": parking
    }])
    prediction = float(model.predict(sample)[0])
    st.success(f"Estimated house price: ₹{prediction:,.0f}")
    st.caption("Educational estimate based on generated sample data, not a real market valuation.")
