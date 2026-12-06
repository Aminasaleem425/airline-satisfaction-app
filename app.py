import gzip
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airline Satisfaction Predictor", page_icon="✈️", layout="centered")

BASE = os.path.dirname(os.path.abspath(__file__))


def find_file(name):
    """File repo ke root mein ho ya model/ folder mein, dono jagah dhoond leta hai."""
    for folder in (BASE, os.path.join(BASE, "model")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return os.path.join(BASE, name)


MODEL_PATH = find_file("airline_model.pkl.gz")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = find_file("airline_model.pkl")
SCALER_PATH = find_file("scaler.pkl")  # optional: sirf tab jab training mein scaler use kiya ho

# Model ko jis order mein columns mile the, wahi order yahan hona chahiye (27 features).
# Ye order pd.get_dummies(df) (drop_first=False) wala hai: pehle numeric, phir dummy columns.
FEATURE_ORDER = [
    "Age",
    "Flight Distance",
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
    "Gender_Female",
    "Gender_Male",
    "Customer Type_Loyal Customer",
    "Customer Type_disloyal Customer",
    "Type of Travel_Business travel",
    "Type of Travel_Personal Travel",
    "Class_Business",
    "Class_Eco",
    "Class_Eco Plus",
]

RATING_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]


@st.cache_resource
def load_artifacts():
    if MODEL_PATH.endswith(".gz"):
        with gzip.open(MODEL_PATH, "rb") as f:
            model = joblib.load(f)
    else:
        model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    return model, scaler


st.title("✈️ Airline Passenger Satisfaction Prediction")
st.write("Apni flight ka data darj karein taake andaza lagaya ja sakay ke passenger satisfied tha ya nahi.")

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Model load nahi ho saka: {type(e).__name__}: {e}")
    import sys

    import numpy
    import sklearn

    size = os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else "file nahi mili"
    st.info(
        f"Model ka path: {MODEL_PATH}\n\n"
        f"File size (bytes): {size} (.gz ka sahi size: 2269612, .pkl ka: 18620558)\n\n"
        f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | "
        f"numpy {numpy.__version__} | joblib {joblib.__version__}"
    )
    st.stop()

# ---------------- Inputs ----------------
st.subheader("Passenger aur flight ki maloomat")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    customer_type = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
    travel_type = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
with col2:
    travel_class = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
    age = st.number_input("Age", min_value=1, max_value=100, value=30)
    distance = st.number_input("Flight Distance", min_value=0, max_value=10000, value=1000)

col3, col4 = st.columns(2)
with col3:
    dep_delay = st.number_input("Departure Delay (minutes)", min_value=0, value=0)
with col4:
    arr_delay = st.number_input("Arrival Delay (minutes)", min_value=0, value=0)

st.subheader("Service ratings (0 = bura, 5 = behtareen)")
ratings = {}
left, right = st.columns(2)
for i, name in enumerate(RATING_COLUMNS):
    with (left if i % 2 == 0 else right):
        ratings[name] = st.slider(name, 0, 5, 3)

# ---------------- Prediction ----------------
if st.button("Predict karein", type="primary"):
    row = {
        "Age": age,
        "Flight Distance": distance,
        **ratings,
        "Departure Delay in Minutes": dep_delay,
        "Arrival Delay in Minutes": arr_delay,
        "Gender_Female": int(gender == "Female"),
        "Gender_Male": int(gender == "Male"),
        "Customer Type_Loyal Customer": int(customer_type == "Loyal Customer"),
        "Customer Type_disloyal Customer": int(customer_type == "disloyal Customer"),
        "Type of Travel_Business travel": int(travel_type == "Business travel"),
        "Type of Travel_Personal Travel": int(travel_type == "Personal Travel"),
        "Class_Business": int(travel_class == "Business"),
        "Class_Eco": int(travel_class == "Eco"),
        "Class_Eco Plus": int(travel_class == "Eco Plus"),
    }
    X = pd.DataFrame([row])[FEATURE_ORDER].values.astype(float)

    try:
        if scaler is not None:
            X = scaler.transform(X)

        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)

        if pred == "satisfied":
            st.success("😊 Passenger **Satisfied** hoga")
        else:
            st.error("😞 Passenger **Neutral ya Dissatisfied** hoga")

        st.write("Imkaan (probability):")
        for cls, p in zip(classes, proba):
            st.progress(float(p), text=f"{cls}: {p * 100:.1f}%")
    except Exception as e:
        st.error(f"Prediction mein masla: {type(e).__name__}: {e}")
        st.exception(e)
