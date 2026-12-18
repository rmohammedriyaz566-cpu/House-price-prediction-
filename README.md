# House Price Prediction – Streamlit

## Files
- `app.py`: Streamlit prediction interface.
- `train_model.py`: trains the California Housing model.
- `requirements.txt`: pinned Python dependencies.
- `house_price_model.joblib`: generated model file; create it before deploying.

## Create the model
Install packages and run:
```bash
pip install -r requirements.txt
python train_model.py
```

## Run locally
```bash
streamlit run app.py
```

## Deploy using Streamlit Community Cloud
Upload `app.py`, `requirements.txt`, and `house_price_model.joblib` to the root of your GitHub repository, then deploy `app.py`.

The app expects a fitted Scikit-learn pipeline trained on these columns:
`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`.

The prediction is an educational estimate based on the California Housing dataset, not a real property valuation.
