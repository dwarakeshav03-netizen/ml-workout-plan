import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

df = pd.read_csv("detailed_data.csv")

goal_encoder = LabelEncoder()
level_encoder = LabelEncoder()
plan_encoder = LabelEncoder()

df["goal_encoded"] = goal_encoder.fit_transform(df["goal"])
df["level_encoded"] = level_encoder.fit_transform(df["level"])
df["plan_encoded"] = plan_encoder.fit_transform(df["workout_plan"])

X = df[["age", "weight", "goal_encoded", "level_encoded"]]
y = df["plan_encoded"]


model = DecisionTreeClassifier()
model.fit(X, y)


st.title("🏋️ Personalized Workout Plan Generator")

age = st.number_input("Enter your age", min_value=10, max_value=100, step=1)
weight = st.number_input("Enter your weight (kg)", min_value=30, max_value=200, step=1)
goal = st.selectbox("Select your goal", df["goal"].unique())
level = st.selectbox("Select your fitness level", df["level"].unique())

if st.button("Generate Workout Plan"):
    
    goal_encoded = goal_encoder.transform([goal])[0]
    level_encoded = level_encoder.transform([level])[0]
    user_input = [[age, weight, goal_encoded, level_encoded]]

    predicted = model.predict(user_input)
    predicted_plan = plan_encoder.inverse_transform(predicted)[0]

    matched_row = df[df["workout_plan"] == predicted_plan].iloc[0]

    st.success(f"✅ Recommended Workout Plan: {matched_row['workout_plan']}")
    st.write(f"📋 **Description:** {matched_row['workout_description']}")
    st.write(f"⏱️ **Duration:** {matched_row['duration_minutes']} minutes")
    st.write(f"🔥 **Estimated Calories Burned:** {matched_row['calories_burned']} kcal")
