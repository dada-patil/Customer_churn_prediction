Telco Customer Churn Prediction App

An interactive Streamlit frontend for the Telco customer churn model in the notebook. It supports single-customer predictions and batch scoring from a CSV upload or a direct CSV link.

## Files

- `telco_churn_app.py` — Streamlit app
- `requirements.txt` — Python dependencies
- `model_pipeline.pkl` — optional, saved scikit-learn pipeline
- `Telecom_Churn.csv` — optional, training dataset used by the notebook

## Setup

Use Python 3.9 or newer. Open a terminal in this folder and install the requirements:

```bash
python -m pip install -r requirements.txt
```

Then start the app:

```bash
streamlit run telco_churn_app.py
```

## Provide a model

The app checks for `model_pipeline.pkl` in the same folder as the app. The file should contain the complete fitted scikit-learn preprocessing and classification pipeline from the notebook, saved with `joblib`.

If the model file is not present, the app can train the same pipeline from `Telecom_Churn.csv` placed beside the app. It can also train from a CSV uploaded in the app sidebar. The training dataset must include these columns:

```text
tenure, MonthlyCharges, TotalCharges, SeniorCitizen, Partner, Dependents,
InternetService, Contract, PaperlessBilling, PaymentMethod, TechSupport, Churn
```

To save the fitted pipeline in the notebook after the `fit` step, run:

```python
import joblib
joblib.dump(model_pipeline, "model_pipeline.pkl")
```

Copy `model_pipeline.pkl` into the same folder as `telco_churn_app.py`.

## Use the app

### Single customer

Open **Customer prediction**, enter the customer’s account and service details, then select **Generate churn prediction**. If the model exposes class probabilities, the app also displays churn and stay probabilities.

### Batch scoring

Open **Batch analysis** and either upload a CSV or enter a direct CSV URL. The data needs these feature columns:

```text
tenure, MonthlyCharges, TotalCharges, SeniorCitizen, Partner, Dependents,
InternetService, Contract, PaperlessBilling, PaymentMethod, TechSupport
```

Extra columns are preserved in the scored output. The table preview can be edited; select **Use edited preview rows for prediction** to score those edited rows. Download the scored results as a CSV.

For a CSV link, use a direct file URL that the machine running Streamlit can access. Private links requiring browser sign-in may not work.

## Notes

- Keep the feature names and categorical values consistent with those used to train the model.
- `TotalCharges` can be blank; the pipeline imputes missing values.
- Predictions are estimates based on the fitted model and should be considered alongside customer context.
