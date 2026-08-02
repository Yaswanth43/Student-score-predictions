import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Student Score Prediction", page_icon="🎓")

st.title("🎓 Student Score Prediction")
st.write("Predict a student's exam score using Machine Learning.")

# Load dataset
df = pd.read_csv("student_scores.csv")

# Features and target
X = df[["Study_Hours", "Attendance", "Previous_Marks", "Assignment_Marks"]]
y = df["Exam_Score"]

# Train model
model = LinearRegression()
model.fit(X, y)

study = st.number_input("Study Hours", min_value=0.0, max_value=24.0, value=5.0)
attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=80.0)
previous = st.number_input("Previous Marks", min_value=0.0, max_value=100.0, value=70.0)
assignment = st.number_input("Assignment Marks", min_value=0.0, max_value=100.0, value=75.0)

if st.button("Predict Score"):
    prediction = model.predict([[study, attendance, previous, assignment]])
    st.success(f"Predicted Exam Score: {prediction[0]:.2f}")

if st.checkbox("Show Dataset"):
    st.dataframe(df)
