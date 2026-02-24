import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rain Prediction", layout="centered")

# =====================================================
# Load trained model + feature list
# =====================================================
@st.cache_resource
def load_model():
    pipe = joblib.load("rain_xgb_pipeline.joblib")
    with open("feature_cols.json", "r") as f:
        feature_cols = json.load(f)
    return pipe, feature_cols

pipe, feature_cols = load_model()


# =====================================================
# UI Header
# =====================================================
st.title("🌧️ Sri Lanka Rain Prediction System")
st.write("Enter key weather conditions to predict probability of rainfall.")

# =====================================================
# City dropdown
# =====================================================
cities = [
    "Colombo","Kandy","Galle","Jaffna","Negombo","Trincomalee",
    "Batticaloa","Anuradhapura","Matara","Kurunegala","Ratnapura",
    "Badulla","Nuwara Eliya","Hambantota","Kalutara","Kegalle",
    "Polonnaruwa","Puttalam","Vavuniya","Mannar","Kilinochchi",
    "Mullaitivu","Ampara","Monaragala","Matale","Gampaha",
    "Chilaw","Avissawella","Hatton","Dambulla"
]

city = st.selectbox("Select City", cities)

# =====================================================
# Important inputs only
# =====================================================
st.subheader("Weather Conditions")

col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input("Temperature (°C)", value=28.0)
    windspeed = st.number_input("Wind Speed (km/h)", value=10.0)

with col2:
    radiation = st.number_input("Solar Radiation", value=200.0)
    month = st.slider("Month", 1, 12, 6)

threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.5)

# =====================================================
# Prediction button
# =====================================================
if st.button("Predict Rain"):

    # Create full feature dictionary with default values
    row = {feat: 0 for feat in feature_cols}

    # Fill user inputs
    if "city" in row:
        row["city"] = city

    if "temperature_2m_mean" in row:
        row["temperature_2m_mean"] = temperature

    if "windspeed_10m_max" in row:
        row["windspeed_10m_max"] = windspeed

    if "shortwave_radiation_sum" in row:
        row["shortwave_radiation_sum"] = radiation

    if "month" in row:
        row["month"] = month

    # Convert to DataFrame
    X_input = pd.DataFrame([row], columns=feature_cols)

    # Predict
    prob = float(pipe.predict_proba(X_input)[:,1][0])
    pred = int(prob >= threshold)

    # Confidence label based on probability distance from threshold
    margin = abs(prob - threshold)

    if margin >= 0.30:
        confidence = "High"
    elif margin >= 0.15:
        confidence = "Medium"
    else:
        confidence = "Low"

    st.write(f"**Confidence:** {confidence}")

    # =====================================================
    # Display result
    # =====================================================
    st.subheader("Result")

    st.metric("Rain Probability", f"{prob:.3f}")

    if pred == 1:
        st.error("🌧️ Prediction: RAIN expected")
    else:
        st.success("☀️ Prediction: NO RAIN expected")

    

    