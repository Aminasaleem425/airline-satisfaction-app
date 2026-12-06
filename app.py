import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Airline Passenger Satisfaction Predictor",
    page_icon="✈️",
    layout="wide",
)

st.title("✈️ Airline Passenger Satisfaction Prediction App")
st.write(
    "Apni flight ka data darj karein taake andaza lagaya ja sakay ke passenger satisfied tha ya nahi."
)


# Safe model loading function
@st.cache_resource
def load_model():
  try:
    return joblib.load("airline_model.pkl")
  except Exception as e:
    return None


model = load_model()

if model is None:
  st.error(
    "⚠️ Model file (`airline_model.pkl`) load hone mein error aa raha hai!"
  )
  st.info(
    "Baraye meherbani ensure karein ke model file GitHub repository ke root"
    " folder mein mojood hai."
  )
else:
  st.success("Model kamyabi se load ho gaya hai! 🚀")

  # Sidebar ya main area mein user inputs ke liye form
  st.subheader("Passenger aur Flight ki Details Darj Karein:")

  col1, col2, col3 = st.columns(3)

  with col1:
    customer_type = st.selectbox(
        "Customer Type", ["Loyal Customer", "Disloyal Customer"]
    )
    type_of_travel = st.selectbox(
        "Type of Travel", ["Personal Travel", "Business travel"]
    )
    class_type = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
    age = st.number_input("Age", min_value=7, max_value=85, value=30)
    flight_distance = st.number_input(
        "Flight Distance", min_value=100, max_value=5000, value=1000
    )

  with col2:
    inflight_wifi = st.slider(
        "Inflight wifi service", min_value=0, max_value=5, value=3
    )
    departure_arrival_time = st.slider(
        "Departure/Arrival time convenient", min_value=0, max_value=5, value=3
    )
    ease_of_online_booking = st.slider(
        "Ease of Online booking", min_value=0, max_value=5, value=3
    )
    gate_location = st.slider("Gate location", min_value=0, max_value=5, value=3)
    food_and_drink = st.slider(
        "Food and drink", min_value=0, max_value=5, value=3
    )

  with col3:
    online_boarding = st.slider(
        "Online boarding", min_value=0, max_value=5, value=3
    )
    seat_comfort = st.slider("Seat comfort", min_value=0, max_value=5, value=3)
    inflight_entertainment = st.slider(
        "Inflight entertainment", min_value=0, max_value=5, value=3
    )
    on_board_service = st.slider(
        "On-board service", min_value=0, max_value=5, value=3
    )
    leg_room_service = st.slider(
        "Leg room service", min_value=0, max_value=5, value=3
    )

  col4, col5 = st.columns(2)
  with col4:
    baggage_handling = st.slider(
        "Baggage handling", min_value=0, max_value=5, value=3
    )
    checkin_service = st.slider(
        "Checkin service", min_value=0, max_value=5, value=3
    )
  with col5:
    inflight_service = st.slider(
        "Inflight service", min_value=0, max_value=5, value=3
    )
    cleanliness = st.slider("Cleanliness", min_value=0, max_value=5, value=3)
    departure_delay = st.number_input(
        "Departure Delay in Minutes", min_value=0, max_value=1500, value=0
    )

  # Prediction Button
  if st.button("Predict Satisfaction", type="primary"):
    # Yahan input data ko DataFrame mein convert kiya jata hai (model ke mutabiq features adjust ho sakte hain)
    input_data = pd.DataFrame({
        "Customer Type": [customer_type],
        "Type of Travel": [type_of_travel],
        "Class": [class_type],
        "Age": [age],
        "Flight Distance": [flight_distance],
        "Inflight wifi service": [inflight_wifi],
        "Departure/Arrival time convenient": [departure_arrival_time],
        "Ease of Online booking": [ease_of_online_booking],
        "Gate location": [gate_location],
        "Food and drink": [food_and_drink],
        "Online boarding": [online_boarding],
        "Seat comfort": [seat_comfort],
        "Inflight entertainment": [inflight_entertainment],
        "On-board service": [on_board_service],
        "Leg room service": [leg_room_service],
        "Baggage handling": [baggage_handling],
        "Checkin service": [checkin_service],
        "Inflight service": [inflight_service],
        "Cleanliness": [cleanliness],
        "Departure Delay in Minutes": [departure_delay],
    })

    try:
      prediction = model.predict(input_data)
      if prediction[0] == 1 or prediction[0] == "satisfied":
        st.success(
            "🎉 **Result: Passenger is Satisfied!** (Khushgawar Safar)"
        )
      else:
        st.warning("⚠️ **Result: Passenger is Neutral or Dissatisfied.**")
    except Exception as e:
      st.error(
          f"Prediction run karne mein error aaya hai: {e}. (Ho sakta hai"
          " features ki columns training data se match na ho rahi hon)"
      )
