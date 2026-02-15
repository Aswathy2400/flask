from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# ================= PATH SAFE LOADING =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, 'model.pkl'), 'rb'))
Fuel_Type_en = pickle.load(open(os.path.join(BASE_DIR, 'Fuel_Type.pkl'), 'rb'))
Transmission_en = pickle.load(open(os.path.join(BASE_DIR, 'Transmission.pkl'), 'rb'))
scaled = pickle.load(open(os.path.join(BASE_DIR, 'scaling.pkl'), 'rb'))

print("All models loaded successfully")

# ================= ROUTES =================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        Year = int(request.form['Year'])
        Present_Price = float(request.form['Present_Price'])
        Kms_Driven = float(request.form['Kms_Driven'])

        # IMPORTANT: Fuel type as string
        Fuel_Type = request.form['Fuel_Type']
        Fuel_Type_val = Fuel_Type_en.transform([Fuel_Type])[0]

        Transmission = request.form['Transmission']
        Transmission_val = Transmission_en.transform([Transmission])[0]

        Owner = int(request.form['Owner'])
        Seller_Type_Individual = int(request.form['Seller_Type_Individual'])

        details = [
            Year,
            Present_Price,
            Kms_Driven,
            Fuel_Type_val,
            Transmission_val,
            Owner,
            Seller_Type_Individual
        ]

        data_out = np.array(details).reshape(1, -1)
        data_scaled = scaled.transform(data_out)

        prediction = model.predict(data_scaled)[0]

        return render_template(
            'index.html',
            prediction_text=f"Estimated Car Price: {round(float(prediction), 2)}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}"
        )

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
