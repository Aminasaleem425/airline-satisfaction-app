import gzip
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SkyPulse | Passenger Satisfaction", page_icon="✈️", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))


def find_file(name):
    """Look for the file in the repo root and in the model/ folder."""
    for folder in (BASE, os.path.join(BASE, "model")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return os.path.join(BASE, name)


# Look for the Random Forest file saved by the notebook first, then older names.
MODEL_PATH = find_file("random_forest_model.pkl")
for _name in ("airline_model.pkl.gz", "airline_model.pkl"):
    if not os.path.exists(MODEL_PATH):
        MODEL_PATH = find_file(_name)

# The model was trained on 27 columns in this exact order:
#   9 one-hot columns first, then 18 numeric columns that were standardized
#   (value - mean) / std. The mean/std values below were recovered from the
#   model's own stored training data, so they match the original scaler.
NUMERIC_SCALING = {
    "Age": (39.3940, 15.1275),
    "Flight Distance": (1186.7562, 995.2209),
    "Inflight wifi service": (2.7315, 1.3271),
    "Departure/Arrival time convenient": (3.0608, 1.5267),
    "Ease of Online booking": (2.7581, 1.3987),
    "Gate location": (2.9790, 1.2775),
    "Food and drink": (3.2014, 1.3299),
    "Online boarding": (3.2497, 1.3491),
    "Seat comfort": (3.4364, 1.3196),
    "Inflight entertainment": (3.3583, 1.3328),
    "On-board service": (3.3822, 1.2893),
    "Leg room service": (3.3482, 1.3171),
    "Baggage handling": (3.6334, 1.1792),
    "Checkin service": (3.3035, 1.2636),
    "Inflight service": (3.6407, 1.1751),
    "Cleanliness": (3.2867, 1.3131),
    "Departure Delay in Minutes": (14.8753, 38.4737),
    "Arrival Delay in Minutes": (15.2158, 38.8831),
}

# Rating groups, used to lay out the "Service ratings" tab
RATING_GROUPS = {
    "🛫 Before the flight": [
        "Ease of Online booking",
        "Checkin service",
        "Gate location",
        "Online boarding",
        "Departure/Arrival time convenient",
    ],
    "💺 On board": [
        "Seat comfort",
        "Leg room service",
        "Inflight entertainment",
        "Inflight wifi service",
        "Food and drink",
        "On-board service",
        "Inflight service",
        "Cleanliness",
    ],
    "🧳 After landing": ["Baggage handling"],
}
RATING_COLUMNS = [name for group in RATING_GROUPS.values() for name in group]

PRESETS = {
    "😊 Happy business traveller": dict(
        gender="Female", customer_type="Loyal Customer", travel_type="Business travel",
        travel_class="Business", age=35, distance=1800, dep_delay=0, arr_delay=0, rating=5,
    ),
    "😐 Average economy traveller": dict(
        gender="Male", customer_type="Loyal Customer", travel_type="Personal Travel",
        travel_class="Eco", age=40, distance=900, dep_delay=10, arr_delay=10, rating=3,
    ),
    "😞 Unhappy economy traveller": dict(
        gender="Male", customer_type="disloyal Customer", travel_type="Personal Travel",
        travel_class="Eco", age=24, distance=600, dep_delay=45, arr_delay=50, rating=1,
    ),
}

DEFAULTS = dict(
    gender="Female", customer_type="Loyal Customer", travel_type="Business travel",
    travel_class="Business", age=30, distance=1000,
