
import streamlit as st
import requests

# Configure dashboard
st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="🏦",
    layout="wide"
)

import os

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

# Dashboard title
st.title("🏦 Customer Intelligence Platform")
st.subheader("Banking Customer Churn Prediction")

# Model performance
st.markdown("### Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Test Accuracy", "84.50%")
m2.metric("ROC-AUC", "0.8658")
m3.metric("Recall", "65.36%")
m4.metric("F1 Score", "63.18%")

st.divider()

# Customer information
st.header("Enter Customer Information")

col1, col2 = st.columns(2)

with col1:

    credit_score = st.slider(
        "Credit Score", 300, 850, 650
    )

    geography = st.selectbox(
        "Geography",
        ["France", "Germany", "Spain"]
    )

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    age = st.slider("Age", 18, 100, 40)

    tenure = st.slider("Tenure (Years)", 0, 10, 3)

with col2:

    balance = st.number_input(
        "Account Balance",
        min_value=0.0,
        value=100000.0
    )

    products = st.selectbox(
        "Number of Products", [1, 2, 3, 4]
    )

    credit_card = st.selectbox(
        "Has Credit Card", ["Yes", "No"]
    )

    active_member = st.selectbox(
        "Active Member", ["Yes", "No"]
    )

    salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=85000.0
    )

# Prepare customer JSON
customer = {
    "CreditScore": credit_score,
    "Geography": geography,
    "Gender": gender,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": products,
    "HasCrCard": int(credit_card == "Yes"),
    "IsActiveMember": int(active_member == "Yes"),
    "EstimatedSalary": salary
}

# Prediction button
if st.button("Predict Customer Churn", type="primary"):

    try:

        response = requests.post(
            API_URL,
            json=customer,
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        probability = result["churn_probability"]
        retention = result["retention_probability"]
        threshold = result["threshold"]

        st.divider()
        st.header("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        c2.metric(
            "Retention Probability",
            f"{retention:.2%}"
        )

        c3.metric(
            "Classification Threshold",
            f"{threshold:.2f}"
        )

        st.progress(probability)

        # Display classification
        if result["predicted_class"] == 1:

            st.error("Customer is likely to churn")

            st.markdown("### Suggested Retention Actions")

            st.write("- Contact the customer")
            st.write("- Understand customer concerns")
            st.write("- Review suitable product offers")
            st.write("- Improve customer engagement")

        else:

            st.success("Customer is likely to stay")

            st.markdown("### Suggested Actions")

            st.write("- Maintain customer satisfaction")
            st.write("- Continue regular engagement")

        # Display API response
        with st.expander("View API Response"):
            st.json(result)

    except requests.RequestException as e:

        st.error(f"API connection failed: {e}")

# Sidebar
with st.sidebar:

    st.title("Project Information")

    st.write("Dataset: Banking Customer Churn")

    st.write("Total Customers: 10,000")

    st.write("Training Samples: 6,000")

    st.write("Validation Samples: 2,000")

    st.write("Testing Samples: 2,000")

    st.write("Selected Model: XGBoost")

    st.write("Optimized Threshold: 0.31")

    st.divider()

    st.markdown("### Technologies Used")

    st.write("""
    - Python
    - SQL
    - Pandas
    - Scikit-learn
    - XGBoost
    - TensorFlow
    - SHAP
    - MLflow
    - FastAPI
    - Streamlit
    """)
