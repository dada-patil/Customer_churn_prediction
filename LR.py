
from pathlib import Path
from io import BytesIO

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ChurnSignal | Telco Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "logistic_regression.pkl"
DATA_PATH = BASE_DIR / "Telecom_Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "SeniorCitizen", "Partner", "Dependents", "InternetService", "Contract",
    "PaperlessBilling", "PaymentMethod", "TechSupport",
]
FEATURES = NUMERIC + CATEGORICAL

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:#172b4d}
.stApp{background:#edf3f9}.block-container{max-width:1320px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#102a43}[data-testid="stSidebar"] *{color:#f7fbff}
[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:#183c59;border:1px solid #52718b;border-radius:12px;padding:10px}
.hero{background:linear-gradient(115deg,#102a43,#176b87);padding:30px 34px;border-radius:18px;color:#fff;margin:0 0 24px;box-shadow:0 8px 24px #102a4326}
.hero h1{color:#fff;font-size:32px;letter-spacing:-.04em;margin:0 0 7px}.hero p{color:#e4f1f7;margin:0;font-size:15px}
.eyebrow{color:#8af0d1;font-size:11px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;margin-bottom:10px}
.stForm,[data-testid="stMetric"],[data-testid="stDataFrame"]{background:#fff;border:1px solid #cbd9e6;border-radius:13px;padding:14px}
[data-testid="stMetricLabel"],[data-testid="stWidgetLabel"]{color:#203b5a;font-weight:700}
[data-testid="stMetricValue"]{color:#102a43;font-weight:800}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{background:#fff;border-color:#8299ad}
div.stButton>button,div.stFormSubmitButton>button,div[data-testid="stDownloadButton"]>button{border:0;border-radius:9px;background:#075985;color:#fff;font-weight:700;min-height:45px}
div.stButton>button:hover,div.stFormSubmitButton>button:hover,div[data-testid="stDownloadButton"]>button:hover{background:#0c3f5d;color:#fff;border:0}
.foot{text-align:center;color:#40566e;font-size:12px;font-weight:700;padding:24px 16px;border-top:1px solid #cbd9e6;margin-top:28px}
</style>
""", unsafe_allow_html=True)


def train_from_csv(csv_bytes: bytes):
    """Fit the same preprocessing + logistic regression pipeline as the notebook."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = pd.read_csv(BytesIO(csv_bytes))
    df.columns = df.columns.str.strip()
    needed = FEATURES + ["Churn"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError("Training CSV is missing columns: " + ", ".join(missing))
    df = df[needed].copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, NUMERIC),
        ("cat", cat_pipe, CATEGORICAL),
    ])
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(df[FEATURES], df["Churn"].astype(str).str.strip())
    return pipe, len(df)


@st.cache_resource(show_spinner=False)
def load_local_model(path: str, modified: float):
    del modified  # included in cache key so replacing the file reloads it
    return joblib.load(path)


def get_model(training_upload):
    if MODEL_PATH.exists():
        return load_local_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime), "Saved pipeline"
    if training_upload is not None:
        model, count = train_from_csv(training_upload.getvalue())
        return model, f"Trained from uploaded dataset ({count:,} rows)"
    if DATA_PATH.exists():
        model, count = train_from_csv(DATA_PATH.read_bytes())
        return model, f"Trained from Telecom_Churn.csv ({count:,} rows)"
    return None, "Model not configured"


def prediction_frame(model, data: pd.DataFrame) -> pd.DataFrame:
    X = data[FEATURES].copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    result = data.copy()
    result["PredictedChurn"] = model.predict(X)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        classes = [str(c).strip().lower() for c in model.classes_]
        yes_idx = next((i for i, c in enumerate(classes) if c in ("yes", "1", "true")), None)
        if yes_idx is not None:
            result["ChurnProbability"] = probs[:, yes_idx]
    return result


with st.sidebar:
    st.markdown("## 📡 ChurnSignal")
    st.caption("TELCO CUSTOMER INTELLIGENCE")
    st.divider()
    page = st.radio("Workspace", ["Customer prediction", "Batch analysis", "Model & data"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Model**  \nLogistic Regression")
    st.markdown("**Target**  \nCustomer churn")
    st.markdown("**Inputs**  \n11 customer features")
    st.divider()
    st.caption("Notebook-aligned preprocessing: median imputation and scaling for numeric fields; most-frequent imputation and one-hot encoding for categories.")
    training_upload = st.file_uploader("Optional training CSV", type="csv", help="Used only if no saved model or local training CSV is available.")

model = None
model_label = ""
try:
    model, model_label = get_model(training_upload)
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")

st.markdown(f"""
<div class="hero"><div class="eyebrow">Customer intelligence · {model_label}</div>
<h1>Spot the churn signal early.</h1>
<p>Explore a customer record or score a full customer list with your trained Telco churn pipeline.</p></div>
""", unsafe_allow_html=True)

if model is None:
    st.warning("Add `model_pipeline.pkl` beside this app, or place `Telecom_Churn.csv` beside it to train the notebook pipeline on startup. You can also upload a training CSV in the sidebar.")
    st.stop()


def customer_inputs(prefix="single"):
    """Render notebook feature fields and return one model-ready record."""
    st.markdown("#### 👤 Customer and account")
    a, b, c = st.columns(3)
    with a:
        tenure = st.number_input("Tenure (months)", 0, 120, 5, key=f"{prefix}_tenure")
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No", key=f"{prefix}_senior")
        partner = st.selectbox("Partner", ["No", "Yes"], key=f"{prefix}_partner")
        dependents = st.selectbox("Dependents", ["No", "Yes"], key=f"{prefix}_dependents")
    with b:
        monthly = st.number_input("Monthly charges ($)", min_value=0.0, value=85.50, step=1.0, key=f"{prefix}_monthly")
        total_known = st.toggle("Total charges are known", value=True, key=f"{prefix}_known")
        total = st.number_input("Total charges ($)", min_value=0.0, value=427.50, step=10.0, disabled=not total_known, key=f"{prefix}_total")
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key=f"{prefix}_internet")
        tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"], key=f"{prefix}_tech")
    with c:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key=f"{prefix}_contract")
        paperless = st.selectbox("Paperless billing", ["Yes", "No"], key=f"{prefix}_paperless")
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], key=f"{prefix}_payment")
    return {
        "tenure": tenure, "MonthlyCharges": monthly,
        "TotalCharges": total if total_known else None,
        "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "InternetService": internet, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "TechSupport": tech,
    }


if page == "Customer prediction":
    st.subheader("Predict one customer")
    st.caption("Adjust any field to explore how the customer profile changes the model estimate.")
    with st.form("customer_form"):
        customer = customer_inputs()
        submitted = st.form_submit_button("🔍  Generate churn prediction", use_container_width=True)
    if submitted:
        try:
            output = prediction_frame(model, pd.DataFrame([customer]))
            churn = str(output.loc[0, "PredictedChurn"]).strip().lower()
            will_churn = churn in ("yes", "1", "true")
            p1, p2, p3 = st.columns(3)
            p1.metric("Model estimate", "Elevated churn" if will_churn else "Lower churn")
            if "ChurnProbability" in output:
                prob = float(output.loc[0, "ChurnProbability"])
                p2.metric("Churn probability", f"{prob:.1%}")
                p3.metric("Stay probability", f"{1-prob:.1%}")
                st.progress(prob, text="Estimated churn probability")
            if will_churn:
                st.warning("The model predicts this customer may leave. Consider a relevant retention check-in.")
            else:
                st.success("The model predicts this customer is more likely to stay.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

elif page == "Batch analysis":
    st.subheader("Score a customer list")
    st.caption("Upload a CSV or provide a direct CSV link. Include the 11 model feature columns; extra columns are preserved in the results.")
    with st.expander("Required input columns", expanded=False):
        st.code(", ".join(FEATURES))
    source = st.radio("Choose data source", ["Upload CSV", "CSV link"], horizontal=True)
    file = None
    url = ""
    if source == "Upload CSV":
        file = st.file_uploader("Customer records CSV", type="csv", key="batch_upload")
    else:
        url = st.text_input("Direct CSV URL", placeholder="https://example.com/customers.csv", help="The URL must be reachable from the Streamlit server.")
        st.caption("Tip: use a direct download link. A regular webpage or private Google Drive preview link may not work.")
    df = None
    try:
        if file is not None:
            df = pd.read_csv(file)
        elif url.strip():
            df = pd.read_csv(url.strip())
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
    if df is not None:
        df.columns = df.columns.str.strip()
        missing = [col for col in FEATURES if col not in df.columns]
        if missing:
            st.error("The CSV is missing required columns: " + ", ".join(missing))
        elif df.empty:
            st.info("The CSV has no customer rows.")
        else:
            st.write(f"Loaded **{len(df):,}** customer records.")
            preview = st.data_editor(df.head(100), use_container_width=True, num_rows="fixed", key="batch_editor", height=330)
            use_preview = st.checkbox("Use edited preview rows for prediction", value=False)
            if st.button("⚡ Score customer list", type="primary", use_container_width=True):
                try:
                    records = preview.copy() if use_preview else df.copy()
                    scored = prediction_frame(model, records)
                    churn_col = scored["PredictedChurn"].astype(str).str.lower()
                    flagged = churn_col.isin(["yes", "1", "true"])
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Customers scored", f"{len(scored):,}")
                    m2.metric("Predicted churn", f"{int(flagged.sum()):,}")
                    m3.metric("Share flagged", f"{flagged.mean():.1%}")
                    st.dataframe(scored, use_container_width=True, hide_index=True)
                    st.download_button("⬇️ Download scored results", scored.to_csv(index=False).encode("utf-8"), "telco_churn_predictions.csv", "text/csv", use_container_width=True)
                except Exception as exc:
                    st.error(f"Batch prediction failed: {exc}")
    else:
        sample = pd.DataFrame([{col: None for col in FEATURES}])
        st.download_button("Download input CSV template", sample.to_csv(index=False).encode("utf-8"), "telco_customer_template.csv", "text/csv")

else:
    st.subheader("Model and data")
    info1, info2, info3 = st.columns(3)
    info1.metric("Algorithm", "Logistic Regression")
    info2.metric("Task", "Binary classification")
    info3.metric("Feature count", len(FEATURES))
    st.markdown("#### Preprocessing used by the notebook")
    st.write("Numerical columns use median imputation and standard scaling. Categorical columns use most-frequent imputation and one-hot encoding. Unknown categories are ignored by the encoder.")
    st.markdown("#### Deployment files")
    st.write("The app looks for `model_pipeline.pkl` next to this script. If it is not present, the app can train the same pipeline from `Telecom_Churn.csv` or a training CSV uploaded in the sidebar.")
    st.code("streamlit run telco_churn_app.py", language="bash")

st.markdown('<div class="foot">CHURNSIGNAL · MODEL-ASSISTED ESTIMATES · REVIEW WITH CUSTOMER CONTEXT<br>— Vijay Patil</div>', unsafe_allow_html=True)
