

"""
AI Business Intelligence Copilot
Upload data -> ask questions in plain English -> get SQL, charts, forecasts,
KPI explanations, and chat with your PDF reports (RAG).
"""

import os
import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from modules import data_utils, llm_utils, forecast_utils

load_dotenv()

st.set_page_config(page_title="AI BI Copilot", layout="wide")
st.title("📊 AI Business Intelligence Copilot")
st.caption("Upload your data, ask questions in plain English, get insights instantly.")

# ---------------------------------------------------------------------------
# Sidebar: API key + model setup
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Setup")
    default_key = os.getenv("GEMINI_API_KEY", "")
    if not default_key:
        try:
            default_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            default_key = ""
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        help="Get a free key at https://aistudio.google.com/app/apikey",
    )
    st.markdown("---")
    st.markdown(
        "**Tabs guide**\n"
        "1. Upload & Profile\n"
        "2. Ask Your Data (NL→SQL)\n"
        "3. Auto Charts\n"
        "4. Forecast\n"
        "5. Chat with PDF (RAG)\n"
        "6. KPI Explainer"
    )

if not api_key:
    st.warning("Enter your Gemini API key in the sidebar to enable AI features.")
    st.stop()

model = llm_utils.configure_gemini(api_key)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = None
if "pdf_index" not in st.session_state:
    st.session_state.pdf_index = None

tabs = st.tabs(
    [
        "1. Upload & Profile",
        "2. Ask Your Data",
        "3. Auto Charts",
        "4. Forecast",
        "5. Chat with PDF",
        "6. KPI Explainer",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Upload & Profile
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Upload a CSV or Excel file")
    file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
    if file is not None:
        try:
            df = data_utils.load_tabular_file(file)
            st.session_state.df = df
            st.success(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns.")
            st.dataframe(df.head(20), use_container_width=True)

            if st.button("Generate AI Executive Summary"):
                with st.spinner("Analyzing dataset..."):
                    profile_str = data_utils.build_profile_string(df)
                    summary = llm_utils.summarize_dataset(model, profile_str)
                st.markdown(summary)
        except Exception as e:
            st.error(f"Could not read file: {e}")

# ---------------------------------------------------------------------------
# TAB 2: Ask Your Data (NL -> SQL via DuckDB)
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Ask a question about your data")
    if st.session_state.df is None:
        st.info("Upload a file in Tab 1 first.")
    else:
        df = st.session_state.df
        question = st.text_input(
            "e.g. What is the total revenue by region?",
            key="nlsql_question",
        )
        if st.button("Run") and question:
            with st.spinner("Generating SQL..."):
                schema_str = data_utils.build_schema_string(df)
                sql = llm_utils.nl_to_sql(model, question, "data", schema_str)
            st.code(sql, language="sql")
            try:
                con = duckdb.connect()
                con.register("data", df)
                result = con.execute(sql).df()
                st.dataframe(result, use_container_width=True)
                with st.spinner("Explaining result..."):
                    explanation = llm_utils.explain_result(
                        model, question, result.head(10).to_string()
                    )
                st.markdown(f"**Insight:** {explanation}")
            except Exception as e:
                st.error(f"Query failed: {e}")

# ---------------------------------------------------------------------------
# TAB 3: Auto Charts
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Auto-generated charts")
    if st.session_state.df is None:
        st.info("Upload a file in Tab 1 first.")
    else:
        df = st.session_state.df
        numeric_cols, categorical_cols, datetime_cols = data_utils.suggest_chart_columns(df)

        col1, col2 = st.columns(2)
        with col1:
            x_axis = st.selectbox("X-axis", options=df.columns, key="chart_x")
        with col2:
            y_axis = st.selectbox(
                "Y-axis (numeric)", options=numeric_cols if numeric_cols else df.columns,
                key="chart_y",
            )
        chart_type = st.radio(
            "Chart type", ["Bar", "Line", "Scatter", "Histogram"], horizontal=True
        )

        try:
            if chart_type == "Bar":
                fig = px.bar(df, x=x_axis, y=y_axis)
            elif chart_type == "Line":
                fig = px.line(df, x=x_axis, y=y_axis)
            elif chart_type == "Scatter":
                fig = px.scatter(df, x=x_axis, y=y_axis)
            else:
                fig = px.histogram(df, x=x_axis)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Could not build chart: {e}")

# ---------------------------------------------------------------------------
# TAB 4: Forecast
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Forecast a metric over time")
    if st.session_state.df is None:
        st.info("Upload a file in Tab 1 first.")
    else:
        df = st.session_state.df
        _, _, datetime_cols = data_utils.suggest_chart_columns(df)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()

        if not datetime_cols or not numeric_cols:
            st.warning("Need at least one date column and one numeric column to forecast.")
        else:
            date_col = st.selectbox("Date column", datetime_cols, key="fc_date")
            value_col = st.selectbox("Value to forecast", numeric_cols, key="fc_value")
            periods = st.slider("Periods to forecast", 3, 24, 12)

            if st.button("Generate Forecast"):
                try:
                    result_df = forecast_utils.forecast_series(
                        df, date_col, value_col, periods
                    )
                    fig = px.line(
                        result_df, x=date_col, y=value_col, color="type",
                        title=f"{value_col} Forecast",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Forecast failed: {e}")

#---------------------------------------------------------------------------
#TAB 5: Chat with PDF (RAG)
#---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Chat with an uploaded PDF report")
    pdf_file = st.file_uploader("Upload a PDF report", type=["pdf"], key="pdf_upload")
    if pdf_file is not None and st.button("Process PDF"):
        with st.spinner("Extracting and indexing PDF..."):
            text = rag_utils.extract_pdf_text(pdf_file)
            chunks = rag_utils.chunk_text(text)
            index, _ = rag_utils.build_faiss_index(chunks)
            st.session_state.pdf_chunks = chunks
            st.session_state.pdf_index = index
        st.success(f"Indexed {len(chunks)} chunks from the PDF.")

    if st.session_state.pdf_chunks is not None:
        pdf_question = st.text_input("Ask a question about this PDF", key="rag_question")
        if st.button("Get Answer") and pdf_question:
            with st.spinner("Retrieving context and answering..."):
                top_chunks = rag_utils.retrieve_top_chunks(
                    pdf_question, st.session_state.pdf_chunks, st.session_state.pdf_index
                )
                answer = llm_utils.rag_answer(model, pdf_question, top_chunks)
            st.markdown(f"**Answer:** {answer}")
            with st.expander("Show retrieved context"):
                for c in top_chunks:
                    st.write(c)
                    st.divider()

#---------------------------------------------------------------------------
#TAB 6: KPI Explainer
#---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Explain a KPI in plain English")
    if st.session_state.df is None:
        st.info("Upload a file in Tab 1 first.")
    else:
        df = st.session_state.df
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            st.warning("No numeric columns found to treat as a KPI.")
        else:
            kpi_col = st.selectbox("Select KPI column", numeric_cols, key="kpi_col")
            if st.button("Explain KPI"):
                s = df[kpi_col].dropna()
                stats_str = (
                    f"count={len(s)}, mean={s.mean():.2f}, min={s.min():.2f}, "
                    f"max={s.max():.2f}, std={s.std():.2f}, "
                    f"first_value={s.iloc[0]:.2f}, last_value={s.iloc[-1]:.2f}"
                )
                with st.spinner("Generating explanation..."):
                    explanation = llm_utils.explain_kpi(model, kpi_col, stats_str)
                st.markdown(explanation)