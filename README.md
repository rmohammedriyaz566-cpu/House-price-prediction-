# House Price Prediction (Streamlit)

## Important: keep these files together
- app.py
- house_price_model.pkl
- requirements.txt
- train_model.py

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Streamlit Community Cloud
Deploy `app.py` from the GitHub repository root. Make sure `house_price_model.pkl` is also uploaded to that same folder.

## Retrain
python train_model.py

Note: the included model is trained on synthetic sample data for educational demonstration only. It is not suitable for real property valuation.
