import streamlit as st
import pickle
import numpy as np
import os

# ================= PATH SAFE LOADING =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, 'model.pkl'), 'rb'))
Fuel_Type_en = pickle.load(open(os.path.join(BASE_DIR, 'Fuel_Type.pkl'), 'rb'))
Transmission_en = pickle.load(open(os.path.join(BASE_DIR, 'Transmission.pkl'), 'rb'))
scaler = pickle.load(open(os.path.join(BASE_DIR, 'scaling.pkl'), 'rb'))

# ================= STREAMLIT CONFIG =================
st.set_page_config(page_title="Car Price Prediction")

st.title("🚗 Car Price Prediction App")
st.write("Enter the car details below to estimate its selling price:")

# ================= INPUT FIELDS =================
col1, col2 = st.columns(2)

with col1:
    Year = st.text_input("Year of Manufacture", "2015")
    Present_Price = st.text_input("Present Price (in lakhs)", "5.0")
    Kms_Driven = st.text_input("Kilometers Driven", "30000")

with col2:
    Fuel_Type = st.selectbox("Fuel Type", ("Petrol", "Diesel", "CNG"))
    Transmission = st.selectbox("Transmission", ("Manual", "Automatic"))
    Owner = st.text_input("Number of Previous Owners", "0")
    Seller_Type = st.selectbox("Seller Type", ("Dealer", "Individual"))

# ================= PREDICTION =================
if st.button("Predict Car Price"):
    try:
        Year = int(Year)
        Present_Price = float(Present_Price)
        Kms_Driven = float(Kms_Driven)
        Owner = int(Owner)

        Fuel_Type_val = Fuel_Type_en.transform([Fuel_Type])[0]
        Transmission_val = Transmission_en.transform([Transmission])[0]
        Seller_Type_val = 1 if Seller_Type == "Individual" else 0

        input_data = np.array([
            Year,
            Present_Price,
            Kms_Driven,
            Fuel_Type_val,
            Transmission_val,
            Owner,
            Seller_Type_val
        ]).reshape(1, -1)

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        st.success(f"💰 Estimated Car Price: ₹ {round(prediction, 2)} Lakhs")

    except ValueError:
        st.error("❌ Please enter valid numeric values.")
