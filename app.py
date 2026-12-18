import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 California House Price Prediction")
st.write("Enter housing details to estimate the median house value.")

MODEL_PATH = Path(__file__).parent / "house_price_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

model = load_model()
if model is None:
    st.error("Model file not found. Run train_model.py first, or add your Colab-trained house_price_model.joblib beside app.py.")
    st.stop()

st.caption("Educational estimate using the California Housing dataset.")

with st.form("house_form"):
    st.subheader("Housing details")
    c1, c2 = st.columns(2)
    with c1:
        med_inc = st.number_input("Median income (dataset units)", 0.0, 20.0, 3.5)
        house_age = st.number_input("Median house age (years)", 1.0, 100.0, 25.0)
        ave_rooms = st.number_input("Average rooms", 0.1, 50.0, 5.0)
        ave_bedrms = st.number_input("Average bedrooms", 0.1, 20.0, 1.0)
    with c2:
        population = st.number_input("Area population", 1.0, 50000.0, 1000.0)
        ave_occup = st.number_input("Average household occupancy", 0.1, 20.0, 3.0)
        latitude = st.number_input("Latitude", 32.0, 42.5, 34.05, format="%.2f")
        longitude = st.number_input("Longitude", -125.0, -114.0, -118.25, format="%.2f")
    submitted = st.form_submit_button("Predict house value")

if submitted:
    features = pd.DataFrame([{
        "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms, "Population": population,
        "AveOccup": ave_occup, "Latitude": latitude, "Longitude": longitude
    }])
    try:
        prediction = float(model.predict(features)[0])
        st.subheader("Estimated median house value")
        st.success(f"${prediction * 100000:,.0f} USD")
        st.caption(f"Model output: {prediction:.3f} (units of $100,000)")
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.info("Check that the saved model was trained with the eight California Housing input columns.")
