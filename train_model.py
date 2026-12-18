import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

rng = np.random.default_rng(42)
n = 3000
area = rng.integers(400, 5001, n)
bedrooms = rng.integers(1, 7, n)
bathrooms = rng.integers(1, 5, n)
age = rng.integers(0, 41, n)
location = rng.integers(0, 3, n)
parking = rng.integers(0, 4, n)
price = np.maximum(
    area * 4200 + bedrooms * 450000 + bathrooms * 300000
    - age * 35000 + location * 1200000 + parking * 180000
    + rng.normal(0, 650000, n), 800000
)
X = pd.DataFrame({
    "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
    "age_years": age, "location_score": location, "parking": parking
})
model = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
model.fit(X, price)
joblib.dump(model, "house_price_model.pkl")
print("Saved house_price_model.pkl")
