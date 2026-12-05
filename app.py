import streamlit as st
import pandas as pd
import joblib

# 1. Load your saved model
model = joblib.load('airline_model.pkl')

# 2. Website Title
st.title("✈️ Airline Passenger Satisfaction Predictor")
st.write("Fill in the passenger details below to predict if they will be satisfied.")

# 3. Input Boxes & Sliders for the User
gender = st.selectbox("Gender", ["Male", "Female"])
customer_type = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
age = st.number_input("Age", min_value=7, max_value=100, value=30)
travel_type = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
travel_class = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
flight_distance = st.number_input("Flight Distance", min_value=30, max_value=10000, value=1000)

st.subheader("Rate the Services (0 = Not Applicable, 1 = Worst, 5 = Best)")
wifi = st.slider("Inflight Wifi Service", 0, 5, 3)
time_conv = st.slider("Departure/Arrival Time Convenient", 0, 5, 3)
online_booking = st.slider("Ease of Online Booking", 0, 5, 3)
gate_location = st.slider("Gate Location", 0, 5, 3)
food_drink = st.slider("Food and Drink", 0, 5, 3)
online_boarding = st.slider("Online Boarding", 0, 5, 4)
seat_comfort = st.slider("Seat Comfort", 0, 5, 4)
entertainment = st.slider("Inflight Entertainment", 0, 5, 4)
onboard_service = st.slider("On-board Service", 0, 5, 4)
leg_room = st.slider("Leg Room Service", 0, 5, 4)
baggage = st.slider("Baggage Handling", 0, 5, 4)
checkin = st.slider("Check-in Service", 0, 5, 3)
inflight_service = st.slider("Inflight Service", 0, 5, 4)
cleanliness = st.slider("Cleanliness", 0, 5, 4)

dep_delay = st.number_input("Departure Delay (Minutes)", min_value=0, value=0)
arr_delay = st.number_input("Arrival Delay (Minutes)", min_value=0.0, value=0.0)

# 4. Predict Button
if st.button("Predict Satisfaction"):
    # Put all user answers into a table matching your dataset columns
    user_data = pd.DataFrame([{
        'Gender': gender,
        'Customer Type': customer_type,
        'Age': age,
        'Type of Travel': travel_type,
        'Class': travel_class,
        'Flight Distance': flight_distance,
        'Inflight wifi service': wifi,
        'Departure/Arrival time convenient': time_conv,
        'Ease of Online booking': online_booking,
        'Gate location': gate_location,
        'Food and drink': food_drink,
        'Online boarding': online_boarding,
        'Seat comfort': seat_comfort,
        'Inflight entertainment': entertainment,
        'On-board service': onboard_service,
        'Leg room service': leg_room,
        'Baggage handling': baggage,
        'Checkin service': checkin,
        'Inflight service': inflight_service,
        'Cleanliness': cleanliness,
        'Departure Delay in Minutes': dep_delay,
        'Arrival Delay in Minutes': arr_delay
    }])

    # Ask the model to predict
    result = model.predict(user_data)[0]

    # Show the final answer on screen
    if result == "satisfied":
        st.success("😊 Prediction: The passenger is SATISFIED!")
    else:
        st.error("😐 Prediction: The passenger is NEUTRAL OR DISSATISFIED.") 