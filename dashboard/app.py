
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "customer_retention_recommendations.csv"
)

API_URL = "http://127.0.0.1:8000"

# ==========================================
# LOAD CUSTOMER DATA
# ==========================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(DATA_PATH)


df = load_data()

# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("📊 Customer Churn Intelligence System")

st.markdown(
    """
    Predict customer churn, understand customer risk,
    explore customer behaviour and generate personalized
    retention strategies using Machine Learning.
    """
)

st.divider()

# ==========================================
# API STATUS
# ==========================================

st.subheader("🔌 Prediction API Status")

try:
    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    if health_response.ok:
        health = health_response.json()

        if health.get("model_loaded") and health.get("preprocessor_loaded"):
            st.success("Prediction API is connected and models are loaded.")
        else:
            st.warning("API is running, but model status needs checking.")
    else:
        st.warning("API health check returned an error.")

except requests.RequestException:
    st.error(
        "Prediction API is not connected. "
        "Start FastAPI in a separate terminal."
    )

st.divider()

# ==========================================
# HISTORICAL CUSTOMER ANALYTICS
# ==========================================

if df.empty:

    st.warning(
        "Customer recommendation dataset was not found. "
        "Check the processed data folder."
    )

else:

    # ======================================
    # KPI METRICS
    # ======================================

    total_customers = len(df)

    churned = (df["Churn"] == "Yes").sum()

    churn_rate = (
        churned / total_customers * 100
        if total_customers > 0 else 0
    )

    high_risk = (df["Risk_Level"] == "High Risk").sum()
    medium_risk = (df["Risk_Level"] == "Medium Risk").sum()
    low_risk = (df["Risk_Level"] == "Low Risk").sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Actual Churn Rate", f"{churn_rate:.2f}%")
    c3.metric("High Risk Customers", f"{high_risk:,}")
    c4.metric("Medium Risk Customers", f"{medium_risk:,}")

    st.divider()

    # ======================================
    # RISK DISTRIBUTION
    # ======================================

    st.subheader("Customer Risk Distribution")

    risk_counts = (
        df["Risk_Level"]
        .value_counts()
        .reindex(["High Risk", "Medium Risk", "Low Risk"])
        .fillna(0)
        .reset_index()
    )

    risk_counts.columns = ["Risk Level", "Customers"]

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Customers",
        hole=0.45,
        title="Customer Risk Segmentation"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================================
    # CHURN ANALYSIS
    # ======================================

    st.subheader("Churn Analysis")

    col1, col2 = st.columns(2)

    with col1:

        contract_data = (
            df.groupby("Contract")["Churn_Probability"]
            .mean()
            .mul(100)
            .reset_index()
        )

        fig1 = px.bar(
            contract_data,
            x="Contract",
            y="Churn_Probability",
            title="Average Predicted Churn Risk by Contract",
            labels={
                "Churn_Probability": "Risk (%)"
            }
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        fig2 = px.histogram(
            df,
            x="Churn_Probability",
            color="Risk_Level",
            nbins=25,
            title="Customer Churn Probability Distribution"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # ======================================
    # CUSTOMER SEARCH
    # ======================================

    st.divider()

    st.subheader("🔍 Customer Risk Explorer")

    search_id = st.text_input("Enter Customer ID")

    risk_filter = st.selectbox(
        "Select Customer Risk",
        ["All", "High Risk", "Medium Risk", "Low Risk"]
    )

    filtered = df.copy()

    if risk_filter != "All":

        filtered = filtered[
            filtered["Risk_Level"] == risk_filter
        ]

    if search_id:

        filtered = filtered[
            filtered["customerID"].astype(str)
            .str.contains(
                search_id,
                case=False,
                na=False
            )
        ]

    columns_to_show = [
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Churn_Probability",
        "Risk_Level"
    ]

    st.dataframe(
        filtered[columns_to_show],
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # RETENTION RECOMMENDATIONS
    # ======================================

    st.divider()

    st.subheader("🎯 Retention Recommendations")

    if not filtered.empty:

        selected_id = st.selectbox(
            "Select Customer",
            filtered["customerID"].tolist()
        )

        customer = filtered[
            filtered["customerID"] == selected_id
        ].iloc[0]

        st.write("Customer ID:", selected_id)

        st.metric(
            "Predicted Churn Probability",
            f"{customer['Churn_Probability'] * 100:.2f}%"
        )

        st.write(
            "Risk Category:",
            customer["Risk_Level"]
        )

        st.write("Recommended Actions:")

        st.write(customer["Recommendations"])

    else:

        st.info(
            "No customers found for the selected filters."
        )

# ==========================================
# LIVE CUSTOMER CHURN PREDICTION
# ==========================================

st.divider()

st.header("🤖 Live Customer Churn Prediction")

st.write(
    "Enter customer information below to predict "
    "the probability of customer churn using the trained ML model."
)

with st.form("customer_prediction_form"):

    st.subheader("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

    with col2:

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    st.subheader("2. Service Information")

    col1, col2 = st.columns(2)

    with col1:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"]
        )

    with col2:

        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"]
        )

    st.subheader("3. Contract and Billing Information")

    col1, col2 = st.columns(2)

    with col1:

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0,
            step=1.0
        )

    submitted = st.form_submit_button(
        "🚀 Predict Customer Churn",
        use_container_width=True
    )

# ==========================================
# SEND CUSTOMER DATA TO FASTAPI
# ==========================================

if submitted:

    customer_payload = {

        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,

        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,

        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,

        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:

        with st.spinner("Analyzing customer churn risk..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_payload,
                timeout=30
            )

        if response.status_code == 200:

            result = response.json()

            st.divider()

            st.subheader("📊 Churn Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Churn Probability",
                f"{result['churn_percentage']:.2f}%"
            )

            col2.metric(
                "Risk Level",
                result["risk_level"]
            )

            col3.metric(
                "Prediction",
                result["prediction"]
            )

            st.progress(
                min(
                    max(result["churn_probability"], 0.0),
                    1.0
                )
            )

            if result["risk_level"] == "High Risk":

                st.error(
                    "⚠️ High churn risk! "
                    "Consider immediate customer retention action."
                )

            elif result["risk_level"] == "Medium Risk":

                st.warning(
                    "⚡ Medium churn risk. "
                    "Consider proactive customer engagement."
                )

            else:

                st.success(
                    "✅ Low churn risk. "
                    "Continue regular customer engagement."
                )

            st.subheader("💡 Suggested Retention Actions")

            if result["risk_level"] == "High Risk":

                st.write(
                    """
                    - Contact the customer proactively.
                    - Offer a suitable loyalty or retention benefit.
                    - Review pricing and service concerns.
                    - Consider a longer-term contract incentive.
                    """
                )

            elif result["risk_level"] == "Medium Risk":

                st.write(
                    """
                    - Share personalized service offers.
                    - Monitor customer satisfaction.
                    - Highlight relevant service benefits.
                    - Follow up on customer concerns.
                    """
                )

            else:

                st.write(
                    """
                    - Maintain service quality.
                    - Continue regular engagement.
                    - Offer relevant upgrades when appropriate.
                    - Reward customer loyalty.
                    """
                )

            # Download prediction result

            result_df = pd.DataFrame([
                {
                    **customer_payload,
                    **result
                }
            ])

            st.download_button(
                label="📥 Download Prediction Report",
                data=result_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="live_customer_churn_prediction.csv",
                mime="text/csv"
            )

        else:

            st.error(
                f"Prediction failed: {response.status_code}"
            )

            st.code(response.text)

    except requests.RequestException as e:

        st.error(
            f"Could not connect to prediction API: {e}"
        )

# ==========================================
# DOWNLOAD HISTORICAL CUSTOMER REPORT
# ==========================================

if not df.empty:

    st.divider()

    st.subheader("📥 Download Customer Report")

    csv_data = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Customer Report",
        data=csv_data,
        file_name="customer_churn_report.csv",
        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.caption(
    "Customer Churn Intelligence System | "
    "Machine Learning + SHAP + SQL + FastAPI + Streamlit"
)
