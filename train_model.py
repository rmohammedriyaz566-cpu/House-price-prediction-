"""Train a demo house-price model on generated sample data."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

rng = np.random.default_rng(42)
n = 3000
area = rng.integers(400, 5001, n)
bedrooms = rng.integers(1, 7, n)
bathrooms = rng.integers(1, 5, n)
age = rng.integers(0, 41, n)
location = rng.integers(0, 3, n)  # 0 rural, 1 suburban, 2 urban
parking = rng.integers(0, 4, n)

# Synthetic price formula in INR; noise makes the task more realistic.
price = (area * 4200 + bedrooms * 450000 + bathrooms * 300000
         - age * 35000 + location * 1200000 + parking * 180000
         + rng.normal(0, 650000, n))
price = np.maximum(price, 800000)

df = pd.DataFrame({
    "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
    "age_years": age, "location_score": location, "parking": parking,
    "price_inr": price
})
X = df.drop(columns="price_inr")
y = df["price_inr"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"MAE: ₹{mean_absolute_error(y_test, pred):,.0f}")
print(f"R²: {r2_score(y_test, pred):.3f}")
joblib.dump(model, "house_price_model.pkl")
print("Saved house_price_model.pkl")
