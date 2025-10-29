import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.metrics import mean_absolute_error

# Import the functions from your pipeline script
from pipeline import load_and_clean_data, train_model

# --- Page Configuration ---
st.set_page_config(
    page_title="Health Insurance Cost Predictor",
    page_icon="🩺",
    layout="wide"
)

# --- Caching ---
# Use @st.cache_data for functions that return data (like a DataFrame)
@st.cache_data
def cached_load_data():
    return load_and_clean_data()

# Use @st.cache_resource for functions that return a machine learning model or database connection
@st.cache_resource
def cached_train_model(df):
    return train_model(df)

# --- Main Application ---
st.title("🩺 Health Insurance Cost Predictor")
st.write("This dashboard uses a machine learning model to predict annual medical charges.")

# Load the data using the cached function
raw_df = cached_load_data()

# Train the model using the cached function
model, train_cols, X_test, y_test = cached_train_model(raw_df)

# --- Sidebar for User Input ---
st.sidebar.header("Enter New Customer Details")
age = st.sidebar.slider("Age", 18, 64, 30)
sex = st.sidebar.radio("Sex", ['male', 'female'])
bmi = st.sidebar.slider("Body Mass Index (BMI)", 15.0, 55.0, 25.0)
children = st.sidebar.selectbox("Number of Children", [0, 1, 2, 3, 4, 5])
smoker = st.sidebar.radio("Smoker?", ['yes', 'no'])
region = st.sidebar.selectbox("Region", ['southwest', 'southeast', 'northwest', 'northeast'])

# --- Prediction Logic ---
if st.sidebar.button("Predict Cost"):
    user_data = pd.DataFrame([{'age': age, 'sex': sex, 'bmi': bmi, 'children': children, 'smoker': smoker, 'region': region}])
    input_df_encoded = pd.get_dummies(user_data, columns=['sex', 'smoker', 'region'], drop_first=True)
    input_df_final = input_df_encoded.reindex(columns=train_cols, fill_value=0)
    prediction = model.predict(input_df_final)[0]
    
    st.header("Predicted Insurance Cost")
    st.success(f"**The estimated annual medical charge is: ₱{prediction:,.2f}**")

st.markdown("---")

# --- EDA Showcase ---
st.header("Exploratory Data Analysis Insights")
# You can now use the 'raw_df' DataFrame to create your plots as before
fig1 = px.histogram(raw_df, x='charges', title="<b>Distribution of Insurance Charges</b>")
st.plotly_chart(fig1)

fig2 = px.box(raw_df, x='smoker', y='charges', title="<b>Medical Charges by Smoking Status</b>")
st.plotly_chart(fig2)

st.markdown("---")

# --- Model Performance ---
st.header("Model Performance")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
st.metric("Mean Absolute Error (MAE) on Test Data", f"₱{mae:,.2f}")

