import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="centered"
)

# ==============================
# LOAD SAVED FILES
# ==============================
MODEL_PATH = "models/diabetes_dtc_bat_model.pkl"
SCALER_PATH = "models/scaler.pkl"
FEATURE_PATH = "models/feature_names.pkl"

# ==============================
# CUSTOM STYLING
# ==============================
st.markdown("""
    <style>
        .main-title {
            text-align: center;
            font-size: 34px;
            font-weight: bold;
            color: #0E4D92;
            margin-bottom: 5px;
        }
        .sub-title {
            text-align: center;
            font-size: 18px;
            color: #444444;
            margin-bottom: 25px;
        }
        .result-box {
            padding: 18px;
            border-radius: 12px;
            text-align: center;
            font-size: 22px;
            font-weight: bold;
            margin-top: 20px;
        }
        .safe {
            background-color: #d4edda;
            color: #155724;
        }
        .risk {
            background-color: #f8d7da;
            color: #721c24;
        }
    </style>
""", unsafe_allow_html=True)

# ==============================
# CHECK FILES
# ==============================
missing_files = []
for path in [MODEL_PATH, SCALER_PATH, FEATURE_PATH]:
    if not os.path.exists(path):
        missing_files.append(path)

if missing_files:
    st.error("Some required model files are missing.")
    st.write("Missing files:")
    for file in missing_files:
        st.write(f"- {file}")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURE_PATH)

# ==============================
# HEADER
# ==============================
st.markdown('<div class="main-title">Diabetes Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title"> ROSIJI AYOMIDE SAMUEL Final Year Project<br>Decision Tree Classifier with Bat Algorithm Optimization</div>',
    unsafe_allow_html=True
)

st.write("Enter the patient details below to predict diabetes status.")

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("About")
st.sidebar.write(
    "This app predicts whether a patient is likely to have diabetes "
    "using a trained Decision Tree model optimized with the Bat Algorithm."
)

st.sidebar.header("Model Inputs")
st.sidebar.write("Fill all patient clinical values carefully before prediction.")

# ==============================
# INPUT FORM
# ==============================
with st.form("prediction_form"):
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
    blood_pressure = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
    insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=79.0, step=1.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.47, step=0.01)
    age = st.number_input("Age", min_value=1, max_value=120, value=33, step=1)

    submit_button = st.form_submit_button("Predict")

# ==============================
# PREDICTION
# ==============================
if submit_button:
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    # Ensure correct feature order
    input_data = input_data[feature_names]

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Probability
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0]
        prob_non_diabetic = probability[0] * 100
        prob_diabetic = probability[1] * 100
    else:
        prob_non_diabetic = None
        prob_diabetic = None

    # Display entered values
    st.subheader("Entered Patient Data")
    st.dataframe(input_data, use_container_width=True)

    # Display result
    if prediction == 1:
        st.markdown(
            '<div class="result-box risk">Prediction Result: Diabetic</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="result-box safe">Prediction Result: Non-Diabetic</div>',
            unsafe_allow_html=True
        )

    # Display probability
    if prob_non_diabetic is not None and prob_diabetic is not None:
        st.subheader("Prediction Confidence")
        st.write(f"**Non-Diabetic Probability:** {prob_non_diabetic:.2f}%")
        st.write(f"**Diabetic Probability:** {prob_diabetic:.2f}%")

        st.progress(min(int(round(prob_diabetic)), 100))

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.caption("Developed for academic and demonstration purposes only. This tool does not replace medical diagnosis.")