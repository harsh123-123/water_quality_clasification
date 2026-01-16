import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# App title
st.title("Water Quality Classification")
st.write("Predict whether water is potable or not using Machine Learning")

# Load dataset
df = pd.read_csv("water_potability.csv")

# Handle missing values
df.fillna(df.mean(), inplace=True)

# Split features and target
X = df.drop("Potability", axis=1)
y = df["Potability"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

st.subheader("Enter Water Quality Parameters")

# User input fields
ph = st.number_input("pH value", 0.0, 14.0, 7.0)
hardness = st.number_input("Hardness", 0.0, 500.0, 150.0)
solids = st.number_input("Solids", 0.0, 100000.0, 20000.0)
chloramines = st.number_input("Chloramines", 0.0, 15.0, 7.0)
sulfate = st.number_input("Sulfate", 0.0, 500.0, 300.0)
conductivity = st.number_input("Conductivity", 0.0, 1000.0, 400.0)
organic_carbon = st.number_input("Organic Carbon", 0.0, 30.0, 10.0)
trihalomethanes = st.number_input("Trihalomethanes", 0.0, 120.0, 60.0)
turbidity = st.number_input("Turbidity", 0.0, 10.0, 4.0)

# Predict button
if st.button("Predict Water Quality"):
    input_data = np.array([[ph, hardness, solids, chloramines, sulfate,
                             conductivity, organic_carbon, trihalomethanes, turbidity]])
    
    input_data = scaler.transform(input_data)
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ Water is POTABLE (Safe for drinking)")
    else:
        st.error("❌ Water is NOT POTABLE (Unsafe for drinking)")
