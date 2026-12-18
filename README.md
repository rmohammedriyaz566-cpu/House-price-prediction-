# House Price Prediction – Streamlit

## Files
- `app.py`: Streamlit interface with interactive prediction.
- `train_model.py`: trains a Linear Regression pipeline and saves the model.
- `requirements.txt`: required Python packages.

## Create the model
Run:
```bash
pip install -r requirements.txt
python train_model.py
```
This downloads the California Housing dataset using Scikit-learn and creates `house_price_model.joblib`.

## Run the app
```bash
streamlit run app.py
```

## Use your Google Colab model
Save the complete fitted Scikit-learn pipeline as:
```python
import joblib
joblib.dump(model, "house_price_model.joblib")
```
Download that file and put it in the same folder as `app.py`.

The model must use these feature columns: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`.

The target is in units of $100,000. This is an educational estimate, not a real-time property valuation.
