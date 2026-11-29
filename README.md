# Road Hazard Risk Predictor — Cameroon

A machine-learning web app that estimates the **road hazard risk level (low / medium / high)** for roads in Cameroon from current conditions, sensor data and road history.

🔗 **Live app:** https://roadhazardapp.streamlit.app

## How it works

1. You enter the current situation:
   - **Location and context**: city (Douala, Yaoundé, Bafoussam, Bamenda), road type, season, traffic density, observed hazard, day and hour
   - **Weather**: rainfall, humidity, temperature, rainfall intensity
   - **History and sensors**: hazards in the last 7 and 30 days, road damage score, accident history, repair frequency, recent reports, sensor alert
2. The app derives feature-store scores: **flood risk**, **road stability**, **congestion risk** and a weighted **combined hazard score**.
3. A trained scikit-learn classifier predicts the risk level and shows:
   - the predicted class, color-coded
   - a confidence breakdown per class (`predict_proba`)
   - the computed scores
   - a recommended action for drivers and authorities

## Tech stack

- Python 3.11
- scikit-learn (model and label encoders saved with joblib)
- pandas, NumPy
- Streamlit (UI, hosted on Streamlit Community Cloud)

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

A dev container config (`.devcontainer/`) is also included for GitHub Codespaces.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app: inputs, feature engineering, prediction, results |
| `road_hazard_model.pkl` | Trained classifier |
| `le_features.pkl` | Label encoders for categorical features |
| `le_target.pkl` | Label encoder for the risk level |
| `feature_columns.pkl` | Column order expected by the model |

## Disclaimer

This is an educational project. Its predictions shouldn't replace official road-safety information.
