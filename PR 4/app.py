import streamlit as st
import pandas as pd
import joblib
import os

path = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(path, "spam_model.pkl"))
scaler = joblib.load(os.path.join(path, "scaler.pkl"))
imputer = joblib.load(os.path.join(path, "imputer.pkl"))
columns = joblib.load(os.path.join(path, "feature_columns.pkl"))
model_name = joblib.load(os.path.join(path, "model_name.pkl"))

st.title("Message Intelligence System")
st.write("Spam Message Classification")
st.write("Model:", model_name)

values = []

for col in columns:
    name = col.replace("_", " ").title()
    value = st.number_input(name, value=0.0)
    values.append(value)

if st.button("Predict Message"):
    data = pd.DataFrame([values], columns=columns)
    data = imputer.transform(data)
    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Spam Message")
    else:
        st.success("Legitimate Message")