# import necessary libraries
import os
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

import pickle
import warnings
warnings.filterwarnings('ignore')

# ================= PATH SAFE CSV LOADING =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, 'car data.csv')

df = pd.read_csv(csv_path)

# ================= OUTLIER HANDLING =================
outlier_cols = ['Year', 'Selling_Price', 'Present_Price', 'Kms_Driven']

def remove_outliers_iqr(data, column):
    q1, q2, q3 = np.percentile(data[column], [25, 50, 75])
    IQR = q3 - q1
    lower_limit = q1 - (1.5 * IQR)
    upper_limit = q3 + (1.5 * IQR)
    data[column] = np.where(data[column] > upper_limit, upper_limit, data[column])
    data[column] = np.where(data[column] < lower_limit, lower_limit, data[column])

for column in outlier_cols:
    remove_outliers_iqr(df, column)

# ================= FEATURE ENGINEERING =================
df.drop(columns=['Car_Name'], inplace=True)

le_fuel = LabelEncoder()
le_trans = LabelEncoder()

df['Fuel_Type'] = le_fuel.fit_transform(df['Fuel_Type'])
df['Transmission'] = le_trans.fit_transform(df['Transmission'])

df = pd.get_dummies(df, columns=['Seller_Type'], drop_first=True)

# ================= SAVE ENCODERS =================
with open(os.path.join(BASE_DIR, 'Fuel_Type.pkl'), 'wb') as f:
    pickle.dump(le_fuel, f)

with open(os.path.join(BASE_DIR, 'Transmission.pkl'), 'wb') as f:
    pickle.dump(le_trans, f)

# ================= SPLIT DATA =================
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

# ================= SCALING =================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with open(os.path.join(BASE_DIR, 'scaling.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

X = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# ================= MODEL TRAINING =================
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# ================= SAVE MODEL =================
with open(os.path.join(BASE_DIR, 'model.pkl'), 'wb') as f:
    pickle.dump(model, f)


