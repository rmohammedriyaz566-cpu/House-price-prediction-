from pathlib import Path
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
data = fetch_california_housing(as_frame=True).frame
X = data.drop(columns=["MedHouseVal"])
y = data["MedHouseVal"]

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", LinearRegression())
])
model.fit(X_train, y_train)
joblib.dump(model, ROOT / "house_price_model.joblib")
print("Saved house_price_model.joblib")
