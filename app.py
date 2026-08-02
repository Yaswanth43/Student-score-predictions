import streamlit as st
import joblib
import numpy as np

st.title("🎓 Student Score Prediction")
model=joblib.load("model.pkl")

study=st.number_input("Study Hours",1.0,12.0,5.0)
attendance=st.number_input("Attendance (%)",0.0,100.0,80.0)
previous=st.number_input("Previous Marks",0.0,100.0,70.0)
assignment=st.number_input("Assignment Marks",0.0,100.0,70.0)

if st.button("Predict"):
    pred=model.predict(np.array([[study,attendance,previous,assignment]]))[0]
    st.success(f"Predicted Exam Score: {pred:.2f}")
