import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction App")
st.write("Predict house prices using Linear Regression.")

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("housing.csv")

# Remove extra spaces from column names
data.columns = data.columns.str.strip()

# Features and Target
X = data[['Area', 'Bedrooms', 'Age']]
y = data['Price']

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Model Performance
# -----------------------------
y_pred = model.predict(X_test)

st.subheader("📊 Model Performance")
st.write(f"**R² Score:** {r2_score(y_test, y_pred):.2f}")
st.write(f"**Mean Absolute Error:** {mean_absolute_error(y_test, y_pred):,.2f}")

# -----------------------------
# User Input
# -----------------------------
st.subheader("🏡 Enter House Details")

area = st.number_input(
    "Area (sq ft)",
    min_value=100.0,
    value=1000.0,
    step=50.0
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=20,
    value=3,
    step=1
)

age = st.number_input(
    "House Age (Years)",
    min_value=0,
    max_value=100,
    value=5,
    step=1
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict House Price"):
    prediction = model.predict([[area, bedrooms, age]])

    st.success(
        f"🏠 Estimated House Price: ₹ {prediction[0]:,.0f}"
    )

# -----------------------------
# Dataset Preview
# -----------------------------
with st.expander("View Dataset"):
    st.dataframe(data)