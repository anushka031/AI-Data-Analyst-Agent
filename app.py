import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils import load_data

st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")

st.title("🤖 AI Data Analyst Agent (Free Version)")

# Upload file
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# ---------------- MAIN ---------------- #

if uploaded_file is not None:

    # Load data
    df = load_data(uploaded_file)

    # 📊 Preview
    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    # 📌 Info
    st.subheader("📌 Dataset Statistics")
    st.write(df.describe())

    # 📉 Missing values
    st.subheader("📉 Missing Values")
    st.write(df.isnull().sum())

    # ---------------- EDA ---------------- #

    st.subheader("📈 Data Visualization")

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

    if len(numeric_cols) > 0:

        selected_col = st.selectbox("Select Column for Histogram", numeric_cols)

        fig, ax = plt.subplots()
        sns.histplot(df[selected_col], kde=True, ax=ax)
        st.pyplot(fig)

    if len(numeric_cols) > 1:

        st.subheader("🔥 Correlation Heatmap")

        fig, ax = plt.subplots()
        sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    # ---------------- INSIGHTS (FREE AI) ---------------- #

    def generate_insights(df):

        insights = []

        # Dataset shape
        insights.append(f"📌 Rows: {df.shape[0]}, Columns: {df.shape[1]}")

        # Missing values
        missing = df.isnull().sum().sum()
        insights.append(f"📉 Total Missing Values: {missing}")

        # Numeric analysis
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

        if len(numeric_cols) > 0:
            col = numeric_cols[0]
            insights.append(f"📊 Average {col}: {df[col].mean():.2f}")
            insights.append(f"📊 Max {col}: {df[col].max()}")
            insights.append(f"📊 Min {col}: {df[col].min()}")

        return "\n".join(insights)

    st.subheader("🤖 AI Insights (Free Mode)")

    if st.button("Generate Insights"):

        with st.spinner("Analyzing data... 🤖"):
            result = generate_insights(df)

        st.success("Analysis Complete!")
        st.write(result)