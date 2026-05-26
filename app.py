import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page config
st.set_page_config(
    page_title="Tuned KNN Regression App",
    page_icon="🏠",
    layout="wide"
)

# Custom Theme CSS
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a, #115e59, #0f172a);
}
* {
    color: white !important;
    font-family: 'Segoe UI', sans-serif;
}
h1, h2, h3, h4 {
    color: white !important;
}
[data-testid="stSidebar"]{
    background: #0f172a;
}
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
}
.stDataFrame {
    background-color: white !important;
    color: black !important;
}
.stDataFrame table {
    color: black !important;
}
.stButton > button {
    background: #0d9488;
    color: white !important;
    border-radius: 10px;
    padding: 8px 18px;
    border: none;
}
.stButton > button:hover {
    background: #0f766e;
}
.main-title{
    background: linear-gradient(90deg, #0d9488, #0b5351);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.4);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
<h1>K-Nearest Neighbors Regression</h1>
<h3>California Housing Price Prediction System (Tuned)</h3>
</div>
""", unsafe_allow_html=True)

# Load Model & Scaler
model = pickle.load(open("model_knn.pkl", "rb"))
scaler = pickle.load(open("scaler_knn.pkl", "rb"))

# Load Dataset
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "EDA", "Model Evaluation", "Prediction"]
)

if page == "Dashboard":
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Features", len(df.columns) - 1)
    c4.metric("Target", "Price")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

elif page == "EDA":
    st.subheader("Exploratory Data Analysis")
    tab1, tab2 = st.tabs(["Distribution", "Correlation"])

    with tab1:
        feature = st.selectbox("Select Feature", df.columns[:-1])
        fig, ax = plt.subplots()
        ax.hist(df[feature], bins=30, color="#0d9488", edgecolor="black")
        ax.set_title(feature)
        st.pyplot(fig)

    with tab2:
        corr = df.corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(corr, cmap="viridis")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.columns)), corr.columns)
        plt.colorbar(im)
        st.pyplot(fig)

elif page == "Model Evaluation":
    X = df.drop("Price", axis=1)
    y = df["Price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_test_scaled = scaler.transform(X_test)
    pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, pred)

    st.subheader("Chosen Hyperparameter Settings")
    ch1, ch2, ch3 = st.columns(3)
    ch1.metric("Neighbors (k)", model.n_neighbors)
    ch2.metric("Weights Mode", model.weights.title())
    ch3.metric("Metric", model.metric.title())

    st.subheader("Performance Metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", round(mae, 3))
    c2.metric("MSE", round(mse, 3))
    c3.metric("RMSE", round(rmse, 3))
    c4.metric("R² Score", round(r2, 3))

    st.subheader("Actual vs Predicted Scatter Plot")
    fig, ax = plt.subplots()
    ax.scatter(y_test, pred, alpha=0.2, color="#0d9488")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    st.pyplot(fig)

elif page == "Prediction":
    st.subheader("Enter House Details")
    c1, c2 = st.columns(2)

    with c1:
        MedInc = st.slider("Median Income", 0.0, 15.0, 3.0)
        HouseAge = st.slider("House Age", 1, 50, 20)
        AveRooms = st.slider("Average Rooms", 1.0, 15.0, 5.0)
        AveBedrms = st.slider("Average Bedrooms", 1.0, 5.0, 1.0)

    with c2:
        Population = st.slider("Population", 0, 5000, 1000)
        AveOccup = st.slider("Average Occupancy", 0.0, 10.0, 3.0)
        Latitude = st.slider("Latitude", 32.0, 42.0, 35.0)
        Longitude = st.slider("Longitude", -125.0, -114.0, -120.0)

    if st.button("Predict Price"):
        data = np.array([[
            MedInc, HouseAge, AveRooms, AveBedrms,
            Population, AveOccup, Latitude, Longitude
        ]])

        scaled_data = scaler.transform(data)
        prediction = model.predict(scaled_data)

        actual_predicted_price = prediction[0] * 100000

        st.markdown(f"""
        <div style="
            background: linear-gradient(90deg, #0d9488, #0b5351);
            padding: 25px;
            border-radius: 20px;
            text-align: center;
            font-size: 28px;
            font-weight: bold;
            color: white;">
            Predicted Price:<br>
            ${actual_predicted_price:.2f}
        </div>
        """, unsafe_allow_html=True)
        st.balloons()