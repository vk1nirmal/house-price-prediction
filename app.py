import streamlit as st
import joblib
import pandas as pd

st.title("🏠 House Price Predictor")

model = joblib.load("house_price_model.pkl")
preprocessor = model.named_steps["preprocessor"]
categorical_features = preprocessor.named_transformers_["cat"]
area_sqft = st.number_input("Area (sqft)", 500, 10000)
bedrooms = st.number_input("Bedrooms", 1, 10)
age = st.number_input("Age of house", 0, 100)
location = st.selectbox("Location", categorical_features.categories_[0].tolist())
X = pd.DataFrame(columns=["area_sqft", "bedrooms", "age", "location"])


if st.button("Predict Price"):
    input_df = pd.DataFrame([[area_sqft, bedrooms, age, location]], columns=X.columns)
    price_pred = model.predict(input_df)[0]
    st.success(f"Predicted House Price: Rs.{price_pred:,.2f}")