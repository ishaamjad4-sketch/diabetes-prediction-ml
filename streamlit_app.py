"""Optional educational interface. Train the model before launching."""
import json
from pathlib import Path

import joblib
import streamlit as st

from diabetes_ml.model import predict

st.set_page_config(page_title="Diabetes ML Lab", page_icon="📊", layout="wide")
st.title("📊 Diabetes ML Lab")
st.caption("An educational classification demo · Linear support vector machine")
st.info("Research demonstration only. This model is not validated for clinical use or diagnosis.")

model_path = Path("artifacts/svm.joblib")
if not model_path.exists():
    st.warning("Train the model first with: diabetes-ml train")
    st.stop()

@st.cache_resource
def load_model(path: str, modified: float):
    return joblib.load(path)

model = load_model(str(model_path), model_path.stat().st_mtime)
with st.sidebar:
    st.header("Experiment")
    st.write("Linear SVM · 80/20 stratified split")
    report = Path("artifacts/metrics.json")
    if report.exists():
        metrics = json.loads(report.read_text(encoding="utf-8"))["test_metrics"]
        st.metric("Holdout accuracy", f"{metrics['accuracy']:.1%}")
        st.metric("Holdout ROC AUC", f"{metrics['roc_auc']:.3f}")
    st.caption("Metrics describe one research dataset split.")

st.subheader("Explore a synthetic example")
st.write("Enter example measurements to see the model’s predicted class.")
with st.form("example"):
    left, right = st.columns(2)
    with left:
        pregnancies = st.number_input("Pregnancies", min_value=0, value=2, step=1)
        glucose = st.number_input("Glucose", min_value=0.0, value=110.0)
        pressure = st.number_input("Blood pressure", min_value=0.0, value=70.0)
        skin = st.number_input("Skin thickness", min_value=0.0, value=25.0)
    with right:
        insulin = st.number_input("Insulin", min_value=0.0, value=85.0)
        bmi = st.number_input("BMI", min_value=0.0, value=27.5)
        pedigree = st.number_input("Diabetes pedigree function", min_value=0.0, value=0.35, format="%.3f")
        age = st.number_input("Age", min_value=0, value=35, step=1)
    submitted = st.form_submit_button("Run example")
if submitted:
    result = predict(model, dict(Pregnancies=pregnancies, Glucose=glucose,
        BloodPressure=pressure, SkinThickness=skin, Insulin=insulin, BMI=bmi,
        DiabetesPedigreeFunction=pedigree, Age=age))
    st.success(f"Model output: {result['label']}")
    st.caption(result["notice"])
