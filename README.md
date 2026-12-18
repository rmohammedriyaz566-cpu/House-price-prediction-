# House Price Prediction – Streamlit

A beginner-friendly machine-learning project with a Streamlit interface, a Random Forest regression model, and interactive price predictions.

## Files
- `app.py` – Streamlit user interface and prediction display
- `house_price_model.pkl` – trained model loaded with joblib
- `train_model.py` – script to retrain the model
- `requirements.txt` – Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model
```bash
python train_model.py
```
This recreates `house_price_model.pkl`.

## Deploy on Streamlit Community Cloud
1. Upload/extract all project files into a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **New app**, select your repository and branch.
4. Set the main file path to `app.py`, then deploy.

## Important data note
The included model is trained on generated synthetic sample data using an illustrative INR pricing formula. It is intended for learning and demonstrating model loading and interactive predictions. It is **not** trained on verified real-estate transactions and should not be used for actual property valuation.
