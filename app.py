import joblib
import pandas as pd
import streamlit as st

# name: (label, possible min, possible max, training min, training max)
FEATURES = {
    "N":           ("Nitrogen (N)",      0, 300,  0, 140),
    "P":           ("Phosphorus (P)",    0, 300,  5, 145),
    "K":           ("Potassium (K)",     0, 300,  5, 205),
    "temperature": ("Temperature (°C)", -10, 60,  8.8, 43.7),
    "humidity":    ("Humidity (%)",      0, 100,  14.2, 100),
    "ph":          ("Soil pH",           0, 14,   3.5, 10),
    "rainfall":    ("Rainfall (mm)",     0, 1000, 20.2, 298.6),
}


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

st.title("🌱 Crop Recommendation")
st.write("Enter your 7 soil and weather values.")

values = {}
columns = st.columns(2)
for i, (name, info) in enumerate(FEATURES.items()):
    values[name] = columns[i % 2].number_input(info[0], value=None, format="%.2f")

if st.button("Predict"):
    errors, warnings = [], []

    for name, (label, low, high, train_low, train_high) in FEATURES.items():
        value = values[name]
        if value is None:
            errors.append(f"{label} is required.")
        elif not low <= value <= high:
            errors.append(f"{label} must be between {low} and {high}.")
        elif not train_low <= value <= train_high:
            warnings.append(f"{label} is outside the training data "
                            f"({train_low} to {train_high}).")

    if errors:
        for message in errors:
            st.error(message)
    else:
        for message in warnings:
            st.warning(message + " The prediction may be unreliable.")
        X = pd.DataFrame([values])  # same column order as in training
        st.success(f"Recommended crop: **{model.predict(X)[0]}**")
