import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="AI Industry Analytics Platform",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Industry Analytics Platform")
st.markdown(
"""
Upload a Banking or Manufacturing dataset and let AI:
- Analyze the data
- Detect anomalies
- Generate charts
- Produce downloadable results
"""
)

# ==========================
# SIDEBAR
# ==========================

st.sidebar.header("Configuration")

industry = st.sidebar.selectbox(
    "Select Industry",
    ["Banking", "Manufacturing"]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# ==========================
# LOAD DATA
# ==========================

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Loaded Successfully!")

    # ==========================
    # PREVIEW DATA
    # ==========================

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # ==========================
    # DATA INFORMATION
    # ==========================

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", len(df))

    with col2:
        st.metric("Columns", len(df.columns))

    with col3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    # ==========================
    # DATA TYPES
    # ==========================

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(dtype_df)

    # ==========================
    # MISSING VALUES
    # ==========================

    st.subheader("Missing Values Analysis")

    nulls = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(nulls)

    # ==========================
    # DESCRIPTIVE STATISTICS
    # ==========================

    st.subheader("Descriptive Statistics")

    st.dataframe(df.describe(include="all"))

    # ==========================
    # NUMERIC FEATURES
    # ==========================

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numeric_cols) < 2:
        st.error(
            "Dataset must contain at least two numeric columns."
        )
        st.stop()

    # ==========================
    # ANOMALY DETECTION
    # ==========================

    st.header("AI Anomaly Detection")

    if industry == "Banking":

        required = [
            "Amount",
            "Account_Balance"
        ]

        if all(col in df.columns for col in required):

            features = df[required]

        else:

            features = df[numeric_cols]

        model = IsolationForest(
            contamination=0.03,
            random_state=42
        )

        df["Anomaly"] = model.fit_predict(features)

        fraud_count = len(
            df[df["Anomaly"] == -1]
        )

        st.metric(
            "Potential Fraud Transactions",
            fraud_count
        )

        st.success(
            f"{fraud_count} potential abnormal transactions detected."
        )

    else:

        required = [
            "Temperature_C",
            "Vibration_mm_s",
            "Pressure_PSI"
        ]

        if all(col in df.columns for col in required):

            features = df[required]

        else:

            features = df[numeric_cols]

        model = IsolationForest(
            contamination=0.04,
            random_state=42
        )

        df["Maintenance_Alert"] = model.fit_predict(features)

        machine_alerts = len(
            df[df["Maintenance_Alert"] == -1]
        )

        st.metric(
            "Potential Maintenance Alerts",
            machine_alerts
        )

        st.success(
            f"{machine_alerts} machines require inspection."
        )

    # ==========================
    # VISUALIZATIONS
    # ==========================

    st.header("Interactive Visualizations")

    x_axis = st.selectbox(
        "Select X-axis",
        numeric_cols
    )

    y_axis = st.selectbox(
        "Select Y-axis",
        numeric_cols,
        index=1
    )

    color_column = None

    if industry == "Banking":
        color_column = "Anomaly"
    else:
        color_column = "Maintenance_Alert"

    fig = px.scatter(
        df,
        x=x_axis,
        y=y_axis,
        color=color_column,
        title=f"{x_axis} vs {y_axis}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ==========================
    # HISTOGRAM
    # ==========================

    st.subheader("Distribution Analysis")

    hist_column = st.selectbox(
        "Select Column",
        numeric_cols
    )

    fig2 = px.histogram(
        df,
        x=hist_column,
        nbins=30,
        title=f"Distribution of {hist_column}"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # ==========================
    # CORRELATION MATRIX
    # ==========================

    st.subheader("Correlation Heatmap")

    corr = df[numeric_cols].corr()

    fig3 = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # ==========================
    # ANOMALY RECORDS
    # ==========================

    st.header("Detected Anomalies")

    if industry == "Banking":

        suspicious = df[
            df["Anomaly"] == -1
        ]

    else:

        suspicious = df[
            df["Maintenance_Alert"] == -1
        ]

    st.dataframe(suspicious)

    # ==========================
    # DOWNLOAD RESULTS
    # ==========================

    st.header("Download Results")

    csv = df.to_csv(index=False)

    st.download_button(
        label="Download Processed Dataset",
        data=csv,
        file_name="AI_Analysis_Results.csv",
        mime="text/csv"
    )

    # ==========================
    # OPTIONAL AI INSIGHTS
    # ==========================

    st.header("AI-Powered Insights (Optional)")

    enable_ai = st.checkbox(
        "Enable AI Interpretation"
    )

    if enable_ai:

        api_key = st.text_input(
            "Enter Groq API Key",
            type="password"
        )

        if api_key:

            try:

                from groq import Groq

                client = Groq(
                    api_key=api_key
                )

                summary = df.describe().to_string()

                prompt = f"""
                Analyze the following dataset.

                Industry:
                {industry}

                Dataset Summary:

                {summary}

                Provide:

                1. Key Findings
                2. Risks
                3. Business Insights
                4. Recommendations
                5. Next Actions
                """

                with st.spinner(
                    "Generating AI Insights..."
                ):

                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ]
                    )

                    ai_result = response.choices[0].message.content

                    st.subheader(
                        "AI Generated Insights"
                    )

                    st.write(ai_result)

            except Exception as e:

                st.error(
                    f"Error: {str(e)}"
                )

else:

    st.info(
        "Upload a Banking or Manufacturing CSV file to begin."
    )
